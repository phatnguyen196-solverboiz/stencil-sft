"""Low-rank Llama adapters and a cache for the unchanged transformer prefix."""

from contextlib import contextmanager
from hashlib import file_digest
import math
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
BASE_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE_WEIGHTS_SHA256 = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
PROJECTIONS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


class LoRALinear(nn.Module):
    """Keep the original linear layer and train only the low-rank residual."""

    def __init__(self, base, rank, scale=2.0):
        super().__init__()
        self.base = base
        self.scale = scale
        self.A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, inputs):
        return self.base(inputs) + self.scale * F.linear(F.linear(inputs, self.A), self.B)


def load_base(location):
    source = str(location or BASE_ID)
    reference = {} if location else {"revision": BASE_REVISION}
    if location:
        with (Path(location) / "model.safetensors").open("rb") as weights:
            if file_digest(weights, "sha256").hexdigest() != BASE_WEIGHTS_SHA256:
                raise ValueError("Local weights do not match the pinned SmolLM2 revision.")
    model = AutoModelForCausalLM.from_pretrained(
        source, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa", **reference
    ).requires_grad_(False).eval()
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **reference)
    if model.config.model_type != "llama" or not tokenizer.is_fast:
        raise ValueError("Stencil expects a Llama-compatible SmolLM2 checkpoint and its fast tokenizer.")
    return model, tokenizer


def block_range(model, last_layers):
    layers = model.model.layers
    if not 1 <= last_layers <= len(layers):
        raise ValueError(f"last_layers must be between 1 and {len(layers)}")
    return range(len(layers) - last_layers, len(layers))


@contextmanager
def lora(model, rank, last_layers):
    installed = {}
    try:
        for index in block_range(model, last_layers):
            block = model.model.layers[index]
            for group, names in PROJECTIONS.items():
                holder = getattr(block, group)
                for name in names:
                    base = getattr(holder, name)
                    installed[f"{index}.{group}.{name}"] = (holder, name, base, LoRALinear(base, rank))
                    setattr(holder, name, installed[f"{index}.{group}.{name}"][-1])
        yield {f"{key}.{side}": getattr(layer, side)
               for key, (_, _, _, layer) in installed.items() for side in ("A", "B")}
    finally:
        for holder, name, original, _ in installed.values():
            setattr(holder, name, original)


def save_adapter(path, parameters, rank, last_layers, seed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    save_file({key: value.detach().cpu() for key, value in parameters.items()}, temp, metadata={
        "base": BASE_ID, "revision": BASE_REVISION, "rank": str(rank), "last_layers": str(last_layers),
        "scale": "2.0", "seed": str(seed), "format": "stencil-lora-v1",
    })
    temp.replace(path)


@torch.no_grad()
def restore_adapter(path, parameters):
    state = load_file(path)
    if state.keys() != parameters.keys():
        raise ValueError("Adapter projections do not match this configuration.")
    for key, value in parameters.items():
        if state[key].shape != value.shape:
            raise ValueError(f"Invalid adapter shape for {key}.")
        value.copy_(state[key])


def rotary_inputs(backbone, hidden):
    positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
    return {"position_ids": positions, "position_embeddings": backbone.rotary_emb(hidden, positions), "use_cache": False}


@torch.no_grad()
def prefix(model, input_ids, boundary):
    """Right padding lies beyond the causal prefix of every scored position."""
    backbone = model.model
    hidden = backbone.embed_tokens(input_ids)
    rotary = rotary_inputs(backbone, hidden)
    for index in range(boundary):
        hidden = backbone.layers[index](hidden, **rotary)
    return hidden.detach()


def suffix(model, hidden, boundary):
    backbone = model.model
    rotary = rotary_inputs(backbone, hidden)
    for index in range(boundary, len(backbone.layers)):
        hidden = backbone.layers[index](hidden, **rotary)
    return backbone.norm(hidden)


def completion_loss(model, cached, labels, boundary, reduction="mean"):
    """Project only sequence positions whose completion targets are scored."""
    final = suffix(model, cached, boundary)
    selected = labels.ne(-100)
    return F.cross_entropy(model.lm_head(final[selected]), labels[selected], reduction=reduction)
