"""Fixed Mix v2 / Fast-dLLM paired evaluation. Run with PYTHONPATH=src."""

from __future__ import annotations

import argparse
import json
import logging
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import median
from contextlib import nullcontext
import hashlib

import numpy as np
import torch
import yaml

from dlmsd.eval import runner
from dlmsd.eval.metrics import summarize_samples
from dlmsd.utils.config import load_config, PERF_FLAGS

ROOT = Path(__file__).resolve().parents[1]
CASES = dict(B0="", B1="CR", T0="", TL="L", TE="E", TC="C", TM="M", TR="R", T1="LECMR")
TEMPLATE = [[-1, 0], [0, 0], [1, 0], [2, 0], [1, 1]]


def case_config(name, args):
    tree = name.startswith("T")
    method = "ours_mix_v2_sys" if tree else "fastdllm_dual"
    overrides = [
        f"model.name={args.checkpoint}",
        f"model.device={args.device}",
        f"eval.limit={args.limit}",
    ]
    if not tree:
        overrides += [
            "decode.tau_base=0.9",
            "drafter.enabled=false",
            "eval.split=dev",
            "eval.warmup=3",
            "eval.warmup_source=gsm8k_train",
            "eval.warmup_start=200",
        ]
    c = load_config(f"configs/methods/{method}.yaml", overrides, ROOT)
    c["perf"] = {
        flag: letter in CASES[name] for flag, letter in zip(PERF_FLAGS, "LECMR")
    }
    c["perf"]["efficient_sdp"] = True
    expected = dict(
        model=dict(dtype="bfloat16", mask_id=126336),
        decode=dict(
            cache="dual",
            gen_length=512,
            block_length=32,
            temperature=0.0,
            base_rule="threshold",
            tau_base=0.9,
            early_stop=True,
        ),
        drafter=dict(enabled=tree),
        eval=dict(
            dataset="gsm8k",
            split="dev",
            seed=0,
            fewshot=0,
            warmup=3,
            warmup_source="gsm8k_train",
            warmup_start=200,
            reuse_warmup_tables=tree,
        ),
        debug=dict(profile=False, check_invariants=False),
    )
    if tree:
        expected["drafter"].update(
            template=TEMPLATE,
            layout="ours",
            max_trees=8,
            max_extra_tokens=32,
            use_left_tree=True,
            gap_policy="no_touch",
            depth1_rule="tau_spec",
            tau_spec=0.8,
            depth1_source="marg",
            cand_source="mix",
            table_k=8,
            marg_k=8,
            mix_scoring="probability",
            w_marg=0.6,
            w_table=0.4,
            table_update="ema",
            ema_new_weight=0.2,
            reset_tables_per_sample=False,
        )
    for section, values in expected.items():
        for key, value in values.items():
            found = c[section].get(key)
            if found != value or type(found) != type(value):
                raise ValueError(
                    f"{name} {section}.{key} expected {value!r}, got {found!r}"
                )
    return c


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def append(path, obj):
    with path.open("a") as f:
        print(json.dumps(obj), file=f)


def summarize(rows):
    result = summarize_samples(rows, "gsm8k", rows[0]["case"])
    result.update(
        ms_per_step=1000 * sum(r["time_s"] for r in rows) / sum(r["nfe"] for r in rows),
        p90_s=float(np.percentile([r["time_s"] for r in rows], 90)),
    )
    return result


def paired(out, rows, repeat):
    stats = {name: summarize(group) for name, group in rows.items()}
    for name, group in rows.items():
        ref = name[0] + "0"
        if ref not in rows:
            if name == "T1" and "B1" in rows:
                assert [(x["id"], x["prompt"]) for x in group] == [
                    (x["id"], x["prompt"]) for x in rows["B1"]
                ]
                for a, b in zip(rows["B1"], group):
                    append(
                        out / "pairs.jsonl",
                        dict(
                            repeat=repeat,
                            id=b["id"],
                            case=name,
                            reference="B1",
                            saved_s=a["time_s"] - b["time_s"],
                        ),
                    )
            continue
        diffs = []
        for a, b in zip(rows[ref], group):
            assert a["repeat"] == b["repeat"] == repeat
            assert (a["id"], a["prompt"]) == (b["id"], b["prompt"])
            fields = [
                k
                for k in [
                    "ids",
                    "nfe",
                    "n_committed",
                    "extras_per_forward",
                    "tree_commits",
                    "sha256",
                    "trace",
                ]
                if a.get(k) != b.get(k)
            ]
            diff = dict(
                repeat=repeat,
                id=b["id"],
                case=name,
                reference=ref,
                changed=fields,
                saved_s=a["time_s"] - b["time_s"],
            )
            if "trace" in fields:
                diff["first"] = next(
                    ([x, y] for x, y in zip(a["trace"], b["trace"]) if x != y),
                    [a["trace"][-1], b["trace"][-1]],
                )
            diffs.append(diff)
            append(out / "pairs.jsonl", diff)
        assert len(diffs) == len(group) == len(rows[ref])
        stats[name].update(
            token_diff=sum("ids" in d["changed"] for d in diffs),
            mismatches=sum(bool(d["changed"]) for d in diffs),
            saved_s=median(d["saved_s"] for d in diffs),
            speedup=stats[name]["tok_per_s"] / stats[ref]["tok_per_s"],
        )
    if "T1" in stats and "B1" in stats:
        assert [(r["repeat"], r["id"], r["prompt"]) for r in rows["T1"]] == [
            (r["repeat"], r["id"], r["prompt"]) for r in rows["B1"]
        ]
        stats["T1"].update(
            fair=stats["T1"]["tok_per_s"] / stats["B1"]["tok_per_s"],
            overhead=stats["T1"]["ms_per_step"] / stats["B1"]["ms_per_step"] - 1,
        )
    return stats


def run(args, out, configs, bundle):
    model, tokenizer, special, eos = bundle
    warm = runner.load_gsm8k_train(200, 3)
    dev = runner.load_examples("gsm8k", "dev", args.limit)
    assert len(warm) == 3 and len(dev) == args.limit
    assert [e["id"] for e in warm] == [f"gsm8k-train-{i}" for i in range(200, 203)]
    assert [e["id"] for e in dev] == [f"gsm8k-dev-{i}" for i in range(args.limit)]
    prompts = {e["id"]: runner._prompt_ids(tokenizer, e, "gsm8k") for e in warm + dev}
    rounds = []
    if args.check:
        from v3_diagnostics import fixed, hit_counts

        fixed(out, model, configs, prompts[dev[0]["id"]])
    for r in range(args.repeats):
        rng = random.Random(42 + r)
        drafters = {n: runner._make_drafter(model, c) for n, c in configs.items()}
        digests = {}
        for phase, examples in [("warmup", warm), ("dev", dev)]:
            rows = {n: [] for n in configs}
            for i, example in enumerate(examples):
                order = list(configs)
                if phase == "dev":
                    rng.shuffle(order)
                key = example["id"]
                append(out / "order.jsonl", dict(repeat=r, id=key, order=order))
                for name in order:
                    c = configs[name]
                    d = drafters[name]
                    if phase == "dev" and i == 0 and d and args.check:
                        d.reset_sample()
                        assert runner.table_digest(d.tables) == digests[name]
                    trace = []
                    if args.check:
                        c["debug"]["trace"] = trace
                    with hit_counts() if args.check else nullcontext() as hits:
                        text, metrics, ids = runner.generate(
                            model,
                            prompts[key],
                            c,
                            tokenizer,
                            special,
                            eos,
                            return_token_ids=True,
                            drafter=d,
                        )
                    row = dict(
                        repeat=r,
                        id=key,
                        case=name,
                        prompt=prompts[key],
                        ids=ids,
                        **metrics,
                        correct=runner._score("gsm8k", example, text),
                    )
                    if args.check:
                        row["trace"] = trace
                        row["hits"] = dict(hits)
                        assert hits["mirror"] == (
                            0 if "C" in CASES[name] else metrics["nfe"]
                        )
                        if "L" in CASES[name] and metrics["tree_steps"]:
                            assert hits["layout"]
                        if "E" in CASES[name]:
                            assert hits["ema"]
                        assert hits["bias"] == (
                            metrics["tree_steps"] if "M" in CASES[name] else 0
                        )
                        if d:
                            row["sha256"] = runner.table_digest(d.tables)
                    rows[name].append(row)
                    append(
                        out / ("samples.jsonl" if phase == "dev" else "warmup.jsonl"),
                        row,
                    )
                    logging.info("%s %s %s NFE %s", r, key, name, row["nfe"])
            for n, d in list(drafters.items()):
                if d:
                    digests[n] = runner.table_digest(d.tables)
                    if phase == "warmup":
                        fresh = runner._make_drafter(model, configs[n])
                        fresh.tables = d.tables.clone()
                        fresh.initial_tables = fresh.tables.clone()
                        drafters[n] = fresh
            dump(out / f"{phase}_{r}.json", digests)
            stats = paired(out, rows, r)
            dump(out / f"{phase}_summary_{r}.json", stats)
            if (
                any(s.get("mismatches") for s in stats.values())
                or len(set(digests.values())) > 1
            ):
                if args.check:
                    raise AssertionError(f"{phase} mismatch, see pairs.jsonl")
                logging.warning(
                    "Divergence in %s round %d, timings diagnostic only", phase, r
                )
        rounds.append(stats)
        dump(
            out / "summary.json",
            dict(
                rounds=rounds,
                medians={
                    n: {
                        k: median(t[n][k] for t in rounds)
                        for k, v in stats[n].items()
                        if isinstance(v, (float, int))
                    }
                    for n in configs
                },
            ),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint", default=".local-eval/llada")
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--check", action="store_true")
    p.add_argument("--events", action="store_true")
    args = p.parse_args()
    if (
        not 1 <= args.limit <= 200
        or args.repeats < 1
        or len(set(args.cases)) != len(args.cases)
    ):
        p.error("invalid size or duplicate cases")
    if args.events and (args.check or args.limit != 2 or args.repeats != 1):
        p.error("--events uses two dev samples, one round and no --check")
    if args.check and any(n[0] + "0" not in args.cases for n in args.cases):
        p.error("include matching reference")
    configs = {n: case_config(n, args) for n in args.cases}
    c = next(iter(configs.values()))
    mc = runner.LLaDAConfig.from_pretrained(args.checkpoint)
    for key, value in dict(
        model_type="llada",
        n_layers=32,
        d_model=4096,
        vocab_size=126464,
        mask_token_id=126336,
    ).items():
        if getattr(mc, key, None) != value:
            raise ValueError(
                f"model.{key} expected {value}, got {getattr(mc, key, None)}"
            )
    mode = "check" if args.check else "events" if args.events else "timing"
    out = ROOT / "outputs" / datetime.now().strftime(f"%Y%m%d_%H%M%S_%f_v3_{mode}")
    out.mkdir(parents=True)
    print(out, flush=True)
    logging.basicConfig(
        filename=out / "run.log", level=logging.INFO, format="%(asctime)s %(message)s"
    )
    for n, config in configs.items():
        (out / f"{n}.yaml").write_text(yaml.safe_dump(config))
    runner.seed_everything(0)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sources = [
        *sorted((ROOT / "src/dlmsd").rglob("*.py")),
        Path(__file__),
        ROOT / "scripts/v3_diagnostics.py",
    ]
    manifest = dict(
        sha256={
            str(path.resolve().relative_to(ROOT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sources
        },
        args=vars(args),
        git=runner._git_state(ROOT),
        python=sys.version,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        numpy=np.__version__,
        device=torch.cuda.get_device_name(),
        threads=torch.get_num_threads(),
        batch=1,
        load=subprocess.getoutput("nvidia-smi"),
    )
    dump(out / "manifest.json", manifest)
    bundle = runner._load_model(c)
    # Strict mode makes unsupported inputs fail instead of silently selecting
    # Flash or math SDPA. Every timing sample therefore uses efficient attention.
    with runner.sdp_context(c, strict_efficient=True) as info:
        manifest["sdpa"] = info
        dump(out / "manifest.json", manifest)
        if args.events:
            from v3_diagnostics import events

            events(out, bundle, configs)
        else:
            run(args, out, configs, bundle)
    manifest["end"] = subprocess.getoutput("nvidia-smi")
    dump(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
