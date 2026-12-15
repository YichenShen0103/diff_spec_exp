#!/usr/bin/env python3
"""Run the fixed v3 GSM8K comparison with strict efficient SDPA.

This entry point deliberately has no template or threshold search. It runs the
fixed public baseline B1 and fixed five optimization combination T1.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


from dlmsd.eval.runner import _load_model, run_evaluation
from dlmsd.utils.config import load_config, PERF_FLAGS


ROOT = Path(__file__).resolve().parents[1]
CASES = ("B1", "T1")


def _config(
    root: Path, case: str, device: str, model: str, limit: int, tag: str
) -> tuple[str, dict[str, Any]]:
    if case == "B1" or case == "B0":
        method = "configs/methods/fastdllm_dual.yaml"
        overrides = [
            "decode.gen_length=512",
            "decode.block_length=32",
            "decode.cache=dual",
            "decode.tau_base=0.9",
            "drafter.enabled=false",
            "eval.dataset=gsm8k",
            "eval.split=dev",
            "eval.warmup=10",
            "eval.warmup_source=gsm8k_train",
            "eval.warmup_start=200",
            "eval.reuse_warmup_tables=false",
        ]
    else:
        method = "configs/methods/ours_mix_v2_sys.yaml"
        overrides = [
            "decode.gen_length=512",
            "decode.block_length=32",
            "decode.cache=dual",
            "decode.tau_base=0.9",
            "drafter.enabled=true",
            "drafter.template=fork5",
            "drafter.tau_spec=0.8",
            "eval.dataset=gsm8k",
            "eval.split=dev",
            "eval.warmup=10",
            "eval.warmup_source=gsm8k_train",
            "eval.warmup_start=200",
            "eval.reuse_warmup_tables=true",
        ]
    overrides.extend(
        [
            f"eval.limit={limit}",
            f"eval.tag={tag}_{case.lower()}",
            f"model.device={device}",
            f"model.name={model}",
        ]
    )
    config = load_config(method, overrides, root)
    enabled = set(PERF_FLAGS if case == "T1" else ("skip_commit_upload", "reuse_rope"))
    config["perf"] = {flag: flag in enabled for flag in PERF_FLAGS}
    config["perf"].update(efficient_sdp=True)
    _assert_fixed_config(config, case)
    return method, config


def _assert_fixed_config(config: dict[str, Any], case: str) -> None:
    assert config["decode"]["gen_length"] == 512
    assert config["decode"]["block_length"] == 32
    assert config["decode"]["cache"] == "dual"
    assert config["decode"]["tau_base"] == 0.9
    # assert config["eval"]["warmup"] == 10
    assert config["eval"]["warmup_source"] == "gsm8k_train"
    assert config["eval"]["warmup_start"] == 200
    assert config["drafter"]["enabled"] is (case == "T1")
    if case == "T1":
        assert config["drafter"]["template"] == [
            [-1, 0],
            [0, 0],
            [1, 0],
            [2, 0],
            [1, 1],
        ]
        assert config["drafter"]["tau_spec"] == 0.8
        assert config["perf"] == {
            "fast_layout": True,
            "fast_ema": True,
            "skip_commit_upload": True,
            "reuse_mask_bias": True,
            "reuse_rope": True,
            "efficient_sdp": True,
        }
    else:
        assert config["perf"]["skip_commit_upload"] is True
        assert config["perf"]["reuse_rope"] is True
        assert config["perf"]["fast_layout"] is False
        assert config["perf"]["fast_ema"] is False


def _summary(run_dir: Path, case: str) -> dict[str, Any]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return {
        "case": case,
        "run_dir": str(run_dir.relative_to(ROOT)),
        "accuracy": summary["accuracy"],
        "n": summary["n"],
        "mean_nfe": summary["mean_nfe"],
        "tpf_eff": summary["tpf_eff"],
        "mean_extras_per_forward": summary["mean_extras_per_forward"],
        "ms_per_step": 1000
        * sum(row["time_s"] for row in _jsonl(run_dir / "samples.jsonl"))
        / sum(row["nfe"] for row in _jsonl(run_dir / "samples.jsonl")),
        "tok_per_s": summary["tok_per_s"],
        "mean_time_s": summary["mean_time_s"],
        "sdpa": json.loads((run_dir / "sdpa.json").read_text(encoding="utf-8")),
    }


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default=".local-eval/llada")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--tag-prefix", default="v3_fixed")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 200:
        parser.error("--limit must be between 1 and 200")

    configs = {
        case: _config(ROOT, case, args.device, args.model, args.limit, args.tag_prefix)
        for case in CASES
    }
    print(configs)
    bundle = None
    rows = []
    for case in CASES:
        method, config = configs[case]
        tag = config["eval"]["tag"]
        run_dir = (
            ROOT
            / config["eval"]["out_dir"]
            / (
                f"{datetime.now():%Y%m%d}_{config['eval']['dataset']}_{Path(method).stem}_"
                f"{config['decode']['cache']}_{tag}"
            )
        )
        if (run_dir / "summary.json").is_file() and args.skip_existing:
            print(f"Reusing {run_dir}", flush=True)
        else:
            if bundle is None:
                print(f"Loading model on {args.device}", flush=True)
                bundle = _load_model(config)
            print(f"Running {case} with strict efficient SDPA", flush=True)
            run_dir = run_evaluation(
                config, ROOT, method, bundle, strict_efficient=True
            )
        rows.append(_summary(run_dir, case))

    baseline, tree = rows
    tree["speedup_vs_baseline"] = tree["tok_per_s"] / baseline["tok_per_s"]
    tree["overhead_vs_baseline"] = tree["ms_per_step"] / baseline["ms_per_step"] - 1
    out = ROOT / "outputs" / f"{args.tag_prefix}_sweep.json"
    out.write_text(
        json.dumps(
            {
                "algorithm": "v3 fixed",
                "cases": rows,
                "strict_efficient": True,
                "command": [sys.executable, *sys.argv],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
