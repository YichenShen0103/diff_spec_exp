#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from dlmsd.eval.runner import run_evaluation
from dlmsd.utils.config import load_config


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run one LLaDA baseline evaluation")
    parser.add_argument("--method", required=True, help="Method YAML file")
    args, overrides = parser.parse_known_args()
    config = load_config(args.method, overrides, root)
    run_dir = run_evaluation(config, root, args.method)
    print(run_dir)


if __name__ == "__main__":
    main()
