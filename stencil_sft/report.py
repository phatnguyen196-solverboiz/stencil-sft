"""Render an offline version of the recorded comparison."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Render a standalone Stencil benchmark report.")
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.benchmark.read_text(encoding="utf-8"))
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("__STENCIL_RESULTS__", payload), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
