"""Shared training budget, matched rank ablation, and free-generation evaluation."""

import json
from pathlib import Path
from time import perf_counter

from safetensors import safe_open
import torch
from transformers import GenerationConfig

from .adapter import BASE_ID, BASE_REVISION, block_range, completion_loss, lora, prefix, restore_adapter, save_adapter
from .corpus import assess, corpus


DEFAULT_SEED = 123
DEFAULT_UPDATES = 72
DEFAULT_RANKS = (2, 8)
DEFAULT_LAYERS = 4
MAX_NEW_TOKENS = 12
IGNORE = -100


def prompt(example, tokenizer):
    return tokenizer.apply_chat_template(example.messages, tokenize=False, add_generation_prompt=True)


def prompt_ids(example, tokenizer):
    return tokenizer(prompt(example, tokenizer), add_special_tokens=False).input_ids


def supervised(example, tokenizer):
    context = prompt_ids(example, tokenizer)
    completion = tokenizer(example.job.target, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
    return context + completion[:-1], [IGNORE] * (len(context) - 1) + completion


def compile_rows(tokenizer, examples):
    pairs = [supervised(example, tokenizer) for example in examples]
    width = max(len(ids) for ids, _ in pairs)
    inputs = [ids + [tokenizer.pad_token_id] * (width - len(ids)) for ids, _ in pairs]
    labels = [target + [IGNORE] * (width - len(target)) for _, target in pairs]
    return torch.tensor(inputs), torch.tensor(labels)


def cache_examples(model, tokenizer, examples, boundary, batch_size=12):
    ids, labels = compile_rows(tokenizer, examples)
    states = torch.cat([prefix(model, batch, boundary) for batch in ids.split(batch_size)])
    return states, labels


def batches(length, batch_size, steps, seed):
    """Each arm sees the same sequence of shuffled minibatches."""
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps // ((length + batch_size - 1) // batch_size) + 1):
        yield from torch.randperm(length, generator=rng).split(batch_size)


def optimize(model, parameters, cached, boundary, steps, batch_size, seed):
    optimizer = torch.optim.AdamW(parameters.values(), lr=0.005, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.0008)
    hidden, labels = cached
    losses = []
    for step, indices in zip(range(steps), batches(len(hidden), batch_size, steps, seed)):
        optimizer.zero_grad(set_to_none=True)
        loss = completion_loss(model, hidden[indices], labels[indices], boundary)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        losses.append(round(loss.item(), 6))
        if (step + 1) % 18 == 0 or step == steps - 1:
            print(f"  update {step + 1}/{steps} | completion loss {loss.item():.3f}", flush=True)
    return losses


@torch.no_grad()
def nll(model, cached, boundary):
    hidden, labels = cached
    total = sum(float(completion_loss(model, states, targets, boundary, "sum"))
                for states, targets in zip(hidden.split(12), labels.split(12)))
    count = int(labels.ne(IGNORE).sum())
    return total / count, count


@torch.inference_mode()
def generate_prompts(model, tokenizer, prompts, batch_size=9, prefix_tokens=None):
    tokenizer.padding_side = "left"
    results = []
    generation = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    for start in range(0, len(prompts), batch_size):
        tokens = tokenizer(prompts[start:start + batch_size], padding=True, add_special_tokens=False, return_tensors="pt")
        prompt_width = tokens.input_ids.size(1)
        generate_options = {}
        if prefix_tokens is not None:
            def allowed_tokens(_batch_id, ids):
                generated = tuple(ids[prompt_width:].tolist())
                if tokenizer.eos_token_id in generated:
                    return [tokenizer.pad_token_id]
                return prefix_tokens[generated]

            generate_options["prefix_allowed_tokens_fn"] = allowed_tokens
        output = model.generate(**tokens, generation_config=generation, **generate_options)
        continuation = output[:, prompt_width:]
        results.extend(tokenizer.batch_decode(continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return results


def generate(model, tokenizer, examples, batch_size=9):
    return generate_prompts(model, tokenizer, [prompt(example, tokenizer) for example in examples], batch_size)


def evaluate(model, tokenizer, datasets, caches, boundary):
    output = {}
    for name in ("wording", "composition"):
        examples = datasets[name]
        answers = generate(model, tokenizer, examples)
        loss, token_count = nll(model, caches[name], boundary)
        records = []
        for example, answer in zip(examples, answers):
            records.append({
                "job": example.job.key, "request": example.request,
                "target": example.job.target, "output": answer, **assess(answer, example.job),
            })
        output[name] = {
            "cases": len(records), "completion_nll": round(loss, 6), "labeled_tokens": token_count,
            "counts": {key: sum(record[key] for record in records)
                       for key in ("parse", "exact", "semantic", "prep", "ink", "finish")},
            "rows": records,
        }
    return output


def model_size(model):
    return sum(parameter.numel() for parameter in model.parameters())


def prepare(model, tokenizer, splits, last_layers):
    boundary = block_range(model, last_layers).start
    start = perf_counter()
    caches = {name: cache_examples(model, tokenizer, items, boundary) for name, items in splits.items()}
    seconds = round(perf_counter() - start, 2)
    print(f"Cached {sum(map(len, splits.values()))} examples after block {boundary} in {seconds}s", flush=True)
    return caches, boundary, seconds


def ledger(model, splits, seed, last_layers, cache_seconds, threads):
    return {
        "base": BASE_ID, "base_revision": BASE_REVISION, "base_params": model_size(model),
        "seed": seed, "threads": threads, "adapted_layers": last_layers, "prefix_cache_seconds": cache_seconds,
        "split_sizes": {name: len(items) for name, items in splits.items()},
        "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy, unrestricted vocabulary", "arms": {},
    }


def run(model, tokenizer, output, seed, steps, batch_size, ranks, last_layers, threads):
    splits = corpus(seed)
    caches, boundary, cache_seconds = prepare(model, tokenizer, splits, last_layers)
    report = ledger(model, splits, seed, last_layers, cache_seconds, threads)
    report.update(updates=steps, batch_size=batch_size)
    for rank in ranks:
        torch.manual_seed(seed)
        print(f"Training rank {rank}", flush=True)
        with lora(model, rank, last_layers) as parameters:
            start = perf_counter()
            losses = optimize(model, parameters, caches["train"], boundary, steps, batch_size, seed)
            train_seconds = round(perf_counter() - start, 2)
            file = output / f"rank-{rank}.safetensors"
            save_adapter(file, parameters, rank, last_layers, seed)
            report["arms"][f"rank_{rank}"] = {
                "adapter": file.name, "trainable_params": sum(param.numel() for param in parameters.values()),
                "losses": losses, "train_seconds": train_seconds,
            }
    print("Evaluating the frozen checkpoint", flush=True)
    baseline = evaluate(model, tokenizer, splits, caches, boundary)
    for rank in ranks:
        print(f"Evaluating rank {rank}", flush=True)
        record = report["arms"][f"rank_{rank}"]
        with lora(model, rank, last_layers) as parameters:
            restore_adapter(output / record["adapter"], parameters)
            record["metrics"] = evaluate(model, tokenizer, splits, caches, boundary)
    report["arms"] = {"base": {"trainable_params": 0, "metrics": baseline}, **report["arms"]}
    return report


def inspect_adapter(path):
    with safe_open(path, framework="pt") as reader:
        metadata = reader.metadata() or {}
    if (metadata.get("base"), metadata.get("revision"), metadata.get("format")) != (
        BASE_ID, BASE_REVISION, "stencil-lora-v1"
    ) or metadata.get("scale") != "2.0":
        raise ValueError("Adapter metadata does not describe this base revision and format.")
    return int(metadata["rank"]), int(metadata["last_layers"]), int(metadata["seed"])


def replay(model, tokenizer, path, threads):
    rank, last_layers, seed = inspect_adapter(path)
    splits = corpus(seed)
    held_out = {name: rows for name, rows in splits.items() if name != "train"}
    caches, boundary, seconds = prepare(model, tokenizer, held_out, last_layers)
    report = ledger(model, splits, seed, last_layers, seconds, threads)
    with lora(model, rank, last_layers) as parameters:
        restore_adapter(path, parameters)
        report["arms"][f"rank_{rank}"] = {"adapter": path.name, "trainable_params": sum(
            param.numel() for param in parameters.values()), "metrics": evaluate(model, tokenizer, splits, caches, boundary)}
    return report


def write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    for arm, values in report["arms"].items():
        for split, record in values["metrics"].items():
            counts = record["counts"]
            print(f"{arm:8} {split:12}  parse {counts['parse']:2}/{record['cases']}  "
                  f"semantic {counts['semantic']:2}/{record['cases']}  exact {counts['exact']:2}/{record['cases']}  "
                  f"NLL {record['completion_nll']:.4f}")
