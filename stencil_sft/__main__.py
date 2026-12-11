import argparse
import json
import os
from pathlib import Path

import torch

from .adapter import load_base
from .experiment import DEFAULT_LAYERS, DEFAULT_RANKS, DEFAULT_SEED, DEFAULT_UPDATES, replay, run, write_report


def positive(raw):
    result = int(raw)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main():
    cli = argparse.ArgumentParser(description="Train and audit a LoRA print-job compiler.")
    cli.add_argument("--base", type=Path, default=os.environ.get("STENCIL_BASE"),
                     help="use a local copy of the pinned base checkpoint")
    cli.add_argument("--threads", type=positive, default=1, help="CPU training and inference threads")
    commands = cli.add_subparsers(dest="command", required=True)
    training = commands.add_parser("run", help="train both rank arms and evaluate alongside the frozen model")
    training.add_argument("--output", type=Path, default=Path("runs/stencil"))
    training.add_argument("--seed", type=int, default=DEFAULT_SEED)
    training.add_argument("--updates", type=positive, default=DEFAULT_UPDATES)
    training.add_argument("--rank", type=positive, nargs="+", default=DEFAULT_RANKS)
    training.add_argument("--last-layers", type=positive, default=DEFAULT_LAYERS)
    training.add_argument("--batch-size", type=positive, default=6)
    evaluation = commands.add_parser("evaluate", help="reproduce an adapted arm from its bundled weights")
    evaluation.add_argument("adapter", type=Path)
    evaluation.add_argument("--output", type=Path, default=Path("runs/replay.json"))
    verification = commands.add_parser("verify", help="compare cached and native logits and check frozen weights")
    verification.add_argument("--output", type=Path, default=Path("runs/verification.json"))
    prediction = commands.add_parser("predict", help="generate a program for a supplied print job")
    prediction.add_argument("request")
    prediction.add_argument("--adapter", type=Path, help="load a trained adapter instead of using the frozen base")
    prediction.add_argument("--constrained", action="store_true", help="allow only valid program token sequences")
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "run" and len(set(args.rank)) != len(args.rank):
        cli.error("rank values must be unique")
    if args.command == "predict" and not args.request.strip():
        cli.error("provide a nonempty print request")
    model, tokenizer = load_base(args.base)
    if args.command == "run":
        result = run(model, tokenizer, args.output, args.seed, args.updates, args.batch_size,
                     args.rank, args.last_layers, args.threads)
        write_report(result, args.output / "benchmark.json")
    elif args.command == "evaluate":
        result = replay(model, tokenizer, args.adapter, args.threads)
        write_report(result, args.output)
    elif args.command == "predict":
        from .inference import predict_request

        result = predict_request(model, tokenizer, args.request, args.adapter, args.constrained)
        print(json.dumps(result, indent=2))
    else:
        from .verify import verify

        result = json.dumps(verify(model, tokenizer), indent=2) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
        print(result, end="")


if __name__ == "__main__":
    main()
