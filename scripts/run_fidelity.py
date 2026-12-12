#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from dlmsd.analysis.fidelity import run_fidelity
from dlmsd.utils.config import load_config


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run M3 GSM8K fidelity analysis")
    parser.add_argument(
        "--method",
        default="configs/methods/fastdllm_none.yaml",
        help="Fast-dLLM method config (M3 fixes threshold=0.9 and cache=none)",
    )
    args, overrides = parser.parse_known_args()
    config = load_config(args.method, overrides, root)
    run_dir = run_fidelity(config, root)
    print(run_dir)


if __name__ == "__main__":
    main()
