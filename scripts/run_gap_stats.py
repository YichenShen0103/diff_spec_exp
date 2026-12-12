#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dlmsd.analysis.gap_stats import GapStatsHook
from dlmsd.decoding.engine import generate
from dlmsd.eval.datasets import load_examples
from dlmsd.eval.metrics import summarize_samples
from dlmsd.eval.runner import _git_state, _load_model, _prompt_ids, _score
from dlmsd.utils.config import load_config
from dlmsd.utils.seed import seed_everything


LOGGER = logging.getLogger(__name__)


def _m2_config(config: dict[str, Any], root: Path) -> dict[str, Any]:
    result = deepcopy(config)
    result["decode"].update(
        {"base_rule": "threshold", "tau_base": 0.9, "cache": "none"}
    )
    result["eval"].update({"dataset": "gsm8k", "split": "dev", "limit": 200})
    tree = yaml.safe_load(
        (root / "configs" / "trees" / "t16.yaml").read_text(encoding="utf-8")
    )
    result["drafter"] = {
        **tree,
        "template_name": "t16",
        "tau_spec": 0.9,
        "depth1_rule": "tau_spec",
        "gap_policy": "no_touch",
        "use_left_tree": True,
        "max_extra_tokens": 96,
        "max_trees": 8,
        "table_k": 8,
        "marg_k": 8,
        "cand_source": "mix",
        "w_table": 1.0,
        "w_marg": 1.0,
        "reset_tables_per_sample": False,
    }
    return result


def run_gap_stats(config: dict[str, Any], root: Path) -> Path:
    config = _m2_config(config, root)
    seed_everything(int(config["eval"]["seed"]))
    examples = load_examples("gsm8k", "dev", 200)
    if len(examples) != 200:
        raise RuntimeError(f"M2 requires 200 GSM8K dev examples, found {len(examples)}")

    date = datetime.now().strftime("%Y%m%d")
    run_dir = root / config["eval"]["out_dir"] / f"{date}_gsm8k_gap_stats_none_m2"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "git_commit.txt").write_text(_git_state(root), encoding="utf-8")
    config_hash = hashlib.sha256(
        yaml.safe_dump(config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(run_dir / "run.log"),
            logging.StreamHandler(),
        ],
        force=True,
    )

    model, tokenizer, special_ids, eos_id = _load_model(config)
    warmup_count = min(int(config["eval"]["warmup"]), len(examples))
    for example in examples[:warmup_count]:
        prompt = _prompt_ids(tokenizer, example, "gsm8k")
        generate(
            model,
            prompt,
            config,
            tokenizer,
            special_ids,
            eos_id,
            return_token_ids=True,
        )
    LOGGER.info("Warmup complete for %d samples", warmup_count)

    first_pass_path = run_dir / "first_pass.jsonl"
    first_pass_meta_path = run_dir / "first_pass.meta.json"
    first_pass: list[dict[str, Any]] = []
    if first_pass_path.exists() or first_pass_meta_path.exists():
        if not first_pass_path.is_file() or not first_pass_meta_path.is_file():
            raise RuntimeError("Incomplete first-pass cache; remove both cache files to rerun")
        metadata = json.loads(first_pass_meta_path.read_text(encoding="utf-8"))
        if metadata.get("config_sha256") != config_hash:
            raise RuntimeError("First-pass cache was produced with a different config")
        for line_number, line in enumerate(
            first_pass_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            sample = json.loads(line)
            index = len(first_pass)
            if index >= len(examples) or sample.get("id") != examples[index]["id"]:
                raise RuntimeError(f"First-pass cache has unexpected sample at line {line_number}")
            first_pass.append(sample)
        if len(first_pass) > len(examples):
            raise RuntimeError("First-pass cache contains more samples than this run")
        LOGGER.info("Resuming first pass from %d/%d cached samples", len(first_pass), len(examples))
    else:
        first_pass_meta_path.write_text(
            json.dumps({"config_sha256": config_hash}) + "\n", encoding="utf-8"
        )

    with first_pass_path.open("a", encoding="utf-8") as first_pass_file:
        for index in range(len(first_pass), len(examples)):
            example = examples[index]
            prompt = _prompt_ids(tokenizer, example, "gsm8k")
            output_text, metrics, token_ids = generate(
                model,
                prompt,
                config,
                tokenizer,
                special_ids,
                eos_id,
                return_token_ids=True,
            )
            sample = {
                "id": example["id"],
                "output_text": output_text,
                "token_ids": token_ids,
                "metrics": metrics,
            }
            first_pass.append(sample)
            first_pass_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
            first_pass_file.flush()
            if (index + 1) % 10 == 0 or index + 1 == len(examples):
                LOGGER.info("First pass completed %d/%d samples", index + 1, len(examples))

    drafter_config = config["drafter"]
    stats_hook = GapStatsHook(
        int(model.config.vocab_size),
        int(config["model"]["mask_id"]),
        drafter_config,
    )
    samples: list[dict[str, Any]] = []
    consistent_count = 0
    mismatch_count = 0
    with (
        (run_dir / "samples.jsonl").open("w", encoding="utf-8") as sample_file,
        (run_dir / "gap_events.jsonl").open("w", encoding="utf-8") as event_file,
    ):
        for index, example in enumerate(examples):
            prompt = _prompt_ids(tokenizer, example, "gsm8k")
            expected = first_pass[index]
            final_ids = np.asarray(prompt + expected["token_ids"], dtype=np.int64)
            stats_hook.begin_sample(final_ids)
            output_text, metrics, token_ids = generate(
                model,
                prompt,
                config,
                tokenizer,
                special_ids,
                eos_id,
                step_hook=stats_hook.on_step,
                prediction_k=max(
                    int(drafter_config["table_k"]), int(drafter_config["marg_k"])
                ),
                return_token_ids=True,
            )
            trajectory_equal = (
                output_text == expected["output_text"]
                and token_ids == expected["token_ids"]
            )
            events = stats_hook.end_sample(trajectory_equal)
            if trajectory_equal:
                consistent_count += 1
                for step in events:
                    event_file.write(
                        json.dumps(
                            {"sample_id": example["id"], **step}, ensure_ascii=False
                        )
                        + "\n"
                    )
            else:
                mismatch_count += 1
                LOGGER.warning(
                    "Trajectory mismatch for %s (text_equal=%s, token_ids_equal=%s)",
                    example["id"],
                    output_text == expected["output_text"],
                    token_ids == expected["token_ids"],
                )

            sample = {
                "id": example["id"],
                "output_text": output_text,
                "correct": _score("gsm8k", example, output_text),
                "nfe": metrics["nfe"],
                "n_committed": metrics["n_committed"],
                "n_eff": metrics["n_eff"],
                "time_s": metrics["time_s"],
                "trajectory_equal": trajectory_equal,
            }
            samples.append(sample)
            sample_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
            sample_file.flush()
            event_file.flush()
            if (index + 1) % 10 == 0 or index + 1 == len(examples):
                LOGGER.info(
                    "Second pass completed %d/%d samples; consistent=%d mismatched=%d",
                    index + 1,
                    len(examples),
                    consistent_count,
                    mismatch_count,
                )

    summary = summarize_samples(samples, "gsm8k", "fastdllm_gap_stats")
    summary["cache"] = "none"
    summary["trajectory_consistent_count"] = consistent_count
    summary["trajectory_mismatch_count"] = mismatch_count
    summary["trajectory_consistency"] = consistent_count / len(examples)
    summary["gap_stats"] = stats_hook.to_dict()
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "gap_stats.json").write_text(
        json.dumps(summary["gap_stats"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("M2 gap statistics saved to %s", run_dir)
    return run_dir


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run two-pass M2 GSM8K gap statistics")
    parser.add_argument(
        "--method",
        default="configs/methods/fastdllm_none.yaml",
        help="Fast-dLLM method config (M2 fixes threshold=0.9 and cache=none)",
    )
    args, overrides = parser.parse_known_args()
    config = load_config(args.method, overrides, root)
    run_dir = run_gap_stats(config, root)
    print(run_dir)


if __name__ == "__main__":
    main()
