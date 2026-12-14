#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from dlmsd.eval.runner import run_evaluation
from dlmsd.utils.config import load_config, validate_config


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run one LLaDA evaluation")
    parser.add_argument("--method", required=True, help="Method YAML file")
    parser.add_argument("--profile", action="store_true", help="Measure decode stage timings")
    args, overrides = parser.parse_known_args()
    if args.profile:
        overrides.append("debug.profile=true")
    config = load_config(args.method, overrides, root)
    validate_config(config)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        run_dir = run_evaluation(config, root, args.method)
    # run_dir = run_evaluation(config, root, args.method)
    print(run_dir)


if __name__ == "__main__":
    main()
