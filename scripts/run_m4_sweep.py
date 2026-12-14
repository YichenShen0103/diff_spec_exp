#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from torch.nn.attention import SDPBackend, sdpa_kernel

from dlmsd.eval.runner import _load_model, run_evaluation
from dlmsd.utils.config import load_config


OURS_TEMPLATES = ("mini3", "mini4", "fork4", "chain4", "fork5", "bonus5")
SPEC_THRESHOLDS = (0.6, 0.7, 0.8)
BASE_THRESHOLDS = (0.9,)
CACHE_MODES = ("dual",)


def _tag_number(value: float) -> str:
    return f"{value:.2f}".replace(".", "")


def _sweep_configs(
    root: Path, device: str, model_name: str, tag_prefix: str
) -> list[tuple[str, str, dict[str, Any]]]:
    configs = []
    for threshold in BASE_THRESHOLDS:
        for cache in CACHE_MODES:
            tag = f"{tag_prefix}_fastdllm_base{_tag_number(threshold)}_{cache}"
            method = f"configs/methods/fastdllm_{cache}.yaml"
            config = load_config(
                method,
                [
                    "eval.dataset=gsm8k",
                    "eval.split=dev",
                    "eval.limit=200",
                    f"eval.tag={tag}",
                    f"model.device={device}",
                    f"model.name={model_name}",
                    f"decode.tau_base={threshold}",
                ],
                root,
            )
            configs.append((tag, method, config))
    for template in OURS_TEMPLATES:
        for threshold in SPEC_THRESHOLDS:
            for cache in CACHE_MODES:
                tag = f"{tag_prefix}_{template}_spec{_tag_number(threshold)}_{cache}"
                overrides = [
                    "eval.dataset=gsm8k",
                    "eval.split=dev",
                    "eval.limit=200",
                    f"eval.tag={tag}",
                    f"model.device={device}",
                    f"model.name={model_name}",
                    f"drafter.template={template}",
                    f"drafter.tau_spec={threshold}",
                    f"decode.cache={cache}",
                ]
                config = load_config("configs/methods/ours_mix_v2.yaml", overrides, root)
                configs.append((tag, "configs/methods/ours_mix_v2.yaml", config))

    return configs


def _run_dir(root: Path, config: dict[str, Any], method: str) -> Path:
    date = datetime.now().strftime("%Y%m%d")
    return (
        root
        / config["eval"]["out_dir"]
        / f"{date}_{config['eval']['dataset']}_{Path(method).stem}_{config['decode']['cache']}_{config['eval']['tag']}"
    )


def _load_summary(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def _has_matching_result(run_dir: Path, config: dict[str, Any]) -> bool:
    config_path = run_dir / "config.yaml"
    summary_path = run_dir / "summary.json"
    if not config_path.is_file() or not summary_path.is_file():
        return False
    try:
        saved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return saved_config == config


def _check_output_directory(run_dir: Path) -> None:
    if (run_dir / "summary.json").exists():
        raise ValueError(
            f"{run_dir} has a completed result with a different or missing config. "
            "Choose a new --tag-prefix for this sweep."
        )


def _pareto(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    frontier = []
    for point in points:
        if not any(
            other[0] >= point[0]
            and other[1] >= point[1]
            and other != point
            for other in points
        ):
            frontier.append(point)
    return sorted(set(frontier))


def _write_plots(root: Path, rows: list[dict[str, Any]], output_name: str) -> list[str]:
    import matplotlib.pyplot as plt

    report_dir = root / "reports"
    report_dir.mkdir(exist_ok=True)
    plot_paths = []
    date = datetime.now().strftime("%Y%m%d")
    for metric, ylabel, filename in (
        ("tpf", "Tokens committed per forward (TPF)", f"{date}_{output_name}_accuracy_tpf.png"),
        ("tok_per_s", "Effective tokens per second", f"{date}_{output_name}_accuracy_speed.png"),
    ):
        figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
        for group in ("Fast-dLLM", "Ours"):
            group_rows = [row for row in rows if row["method"] == group]
            axis.scatter(
                [row["accuracy"] for row in group_rows],
                [row[metric] for row in group_rows],
                alpha=0.65,
                label=group,
            )
            frontier = _pareto(
                [(row["accuracy"], row[metric]) for row in group_rows]
            )
            if len(frontier) > 1:
                axis.plot(
                    [point[0] for point in frontier],
                    [point[1] for point in frontier],
                    linewidth=1.5,
                )
        axis.set_xlabel("GSM8K dev accuracy")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        axis.legend()
        path = report_dir / filename
        figure.savefig(path, dpi=180)
        plt.close(figure)
        plot_paths.append(str(path.relative_to(root)))
    return plot_paths


def _select_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ours = [row for row in rows if row["method"] == "Ours"]
    fastdllm = [row for row in rows if row["method"] == "Fast-dLLM"]
    baseline_accuracy = max(row["accuracy"] for row in fastdllm)
    # TODO(spec): §12.1 leaves the selection objective and accuracy tolerance open.
    eligible = [row for row in ours if row["accuracy"] >= baseline_accuracy - 0.02]
    if not eligible:
        eligible = ours
    return max(
        eligible,
        key=lambda row: (row["tok_per_s"], row["accuracy"], row["tpf"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the M4 GSM8K dev sweep, choose a configuration, and evaluate it."
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default=".local-eval/llada")
    parser.add_argument("--tag-prefix", default="m4_dev")
    parser.add_argument("--skip-final", action="store_true", help="Only run the dev sweep")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    sweep = _sweep_configs(root, args.device, args.model, args.tag_prefix)
    bundle = None
    rows: list[dict[str, Any]] = []
    for index, (tag, method, config) in enumerate(sweep, 1):
        run_dir = _run_dir(root, config, method)
        if _has_matching_result(run_dir, config):
            print(f"[{index}/{len(sweep)}] Reusing {run_dir}", flush=True)
        else:
            _check_output_directory(run_dir)
            if bundle is None:
                print(f"Loading model on {args.device}", flush=True)
                bundle = _load_model(config)
            print(f"[{index}/{len(sweep)}] Running {tag}", flush=True)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                run_dir = run_evaluation(config, root, method, bundle)
        summary = _load_summary(run_dir)
        rows.append(
            {
                "tag": tag,
                "method": "Ours" if config["drafter"]["enabled"] else "Fast-dLLM",
                "template": config["drafter"].get("template")
                if config["drafter"]["enabled"]
                else None,
                "tau_spec": config["drafter"].get("tau_spec"),
                "tau_base": config["decode"].get("tau_base"),
                "cache": config["decode"]["cache"],
                "run_dir": str(run_dir.relative_to(root)),
                "accuracy": summary["accuracy"],
                "tpf": summary["tpf"],
                "tok_per_s": summary["tok_per_s"],
            }
        )

    selected = _select_config(rows)
    payload: dict[str, Any] = {
        "dataset": "gsm8k dev first 200",
        "selection_rule": (
            "Among Ours runs within 2 percentage points of the best Fast-dLLM dev accuracy, "
            "choose the highest tok/s, then accuracy, then TPF. If none qualify, choose among all Ours runs."
        ),
        "runs": rows,
        "selected": selected,
    }
    output_name = "m4" if args.tag_prefix == "m4_dev" else args.tag_prefix
    plot_name = "M4" if args.tag_prefix == "m4_dev" else args.tag_prefix
    plot_paths = _write_plots(root, rows, plot_name)
    payload["plots"] = plot_paths
    artifact_path = root / "outputs" / f"{output_name}_sweep.json"
    artifact_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {selected['tag']}", flush=True)

    dev_runs = [str(root / row["run_dir"]) for row in rows]
    summary_command = [
        sys.executable,
        str(root / "scripts" / "summarize.py"),
        *dev_runs,
    ]
    result = subprocess.run(summary_command, cwd=root, check=True, capture_output=True, text=True)
    (root / "outputs" / f"{output_name}_sweep_table.md").write_text(
        result.stdout, encoding="utf-8"
    )

    if not args.skip_final:
        selected_config = next(
            config for tag, _, config in sweep if tag == selected["tag"]
        )
        method = "configs/methods/ours_mix_v2.yaml"
        for dataset, split, limit in (
            ("gsm8k", "test", None),
            # ("humaneval", "test", None),
        ):
            final_tag = f"{output_name}_selected_{dataset}"
            final_config = dict(selected_config)
            final_config["eval"] = dict(
                selected_config["eval"],
                dataset=dataset,
                split=split,
                limit=limit,
                tag=final_tag,
            )
            final_dir = _run_dir(root, final_config, method)
            if _has_matching_result(final_dir, final_config):
                print(f"Reusing {final_dir}", flush=True)
                continue
            _check_output_directory(final_dir)
            if bundle is None:
                bundle = _load_model(final_config)
            print(f"Running selected configuration on {dataset}", flush=True)

            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                run_evaluation(final_config, root, method, bundle)


if __name__ == "__main__":
    main()
