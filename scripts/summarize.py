#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize completed evaluation runs")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    baseline = None
    if args.baseline:
        baseline = json.loads((args.baseline / "summary.json").read_text(encoding="utf-8"))

    headers = ["run", "dataset", "n", "acc", "NFE", "TPF", "TPF_eff", "s/sample", "tok/s", "speedup", "extras/fwd", "tree commit"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for run in args.runs:
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        speedup = ""
        if baseline and summary["mean_time_s"]:
            speedup = f"{baseline['mean_time_s'] / summary['mean_time_s']:.3f}"
        row = [
            run.name,
            summary["dataset"],
            str(summary["n"]),
            f"{summary['accuracy']:.4f}",
            f"{summary['mean_nfe']:.2f}",
            f"{summary['tpf']:.3f}",
            f"{summary['tpf_eff']:.3f}",
            f"{summary['mean_time_s']:.3f}",
            f"{summary['tok_per_s']:.3f}",
            speedup,
            f"{summary.get('mean_extras_per_forward', 0.0):.3f}",
            f"{summary.get('tree_commit_fraction', 0.0):.3f}",
        ]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
