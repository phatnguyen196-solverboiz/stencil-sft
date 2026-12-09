"""Check the cached decomposition against the exact pinned model forward."""

from hashlib import sha256

import torch
from torch.nn import functional as F

from .adapter import block_range, completion_loss, lora, prefix, suffix
from .corpus import corpus
from .experiment import compile_rows


def fingerprint(parameters):
    digest = sha256()
    for name, parameter in parameters.items():
        digest.update(name.encode("utf-8"))
        digest.update(memoryview(parameter.detach().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


@torch.no_grad()
def compare(model, cached, ids, labels, boundary):
    eligible = labels.ne(-100)
    reference = model(ids, use_cache=False).logits[eligible]
    reduced = model.lm_head(suffix(model, cached, boundary)[eligible])
    torch.testing.assert_close(reference, reduced, rtol=1e-4, atol=3e-4)
    expected = F.cross_entropy(reference, labels[eligible])
    actual = F.cross_entropy(reduced, labels[eligible])
    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-5)
    return {"max_completion_logit_delta": float((reference - reduced).abs().max()),
            "completion_loss_delta": float((expected - actual).abs())}


def verify(model, tokenizer, last_layers=4):
    examples = corpus()["train"][:3]
    ids, labels = compile_rows(tokenizer, examples)
    boundary = block_range(model, last_layers).start
    original = dict(model.named_parameters())
    original_hash = fingerprint(original)
    cache = prefix(model, ids, boundary)
    base = compare(model, cache, ids, labels, boundary)
    torch.manual_seed(423)
    with lora(model, 2, last_layers) as parameters:
        before = {name: value.detach().clone() for name, value in parameters.items()}
        optimizer = torch.optim.AdamW(parameters.values(), lr=0.005)
        loss = completion_loss(model, cache, labels, boundary)
        loss.backward()
        optimizer.step()
        changed = sum(not torch.equal(before[name], value) for name, value in parameters.items())
        if not changed or any(item.requires_grad or item.grad is not None for item in original.values()):
            raise AssertionError("Expected an adapter-only update and a fully frozen backbone.")
        adapted = compare(model, cache, ids, labels, boundary)
    final_hash = fingerprint(dict(model.named_parameters()))
    if original_hash != final_hash:
        raise AssertionError("Base parameters changed during the optimizer step.")
    return {"base_forward": base, "adapted_forward": adapted, "base_unchanged": True,
            "base_fp32_digest": original_hash, "adapter_tensors_changed": changed,
            "adapter_tensor_count": len(before), "right_padded_batch_size": len(examples)}
