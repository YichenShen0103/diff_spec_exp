from __future__ import annotations

import json
import hashlib
from contextlib import contextmanager
import logging
import subprocess
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoTokenizer

from dlmsd.models.llada.configuration_llada import LLaDAConfig
from dlmsd.models.llada.modeling_llada import LLaDAModelLM
from dlmsd.decoding.engine import generate
from dlmsd.spec.drafter import TreeDrafter
from dlmsd.eval.code_exec import humaneval_correct
from dlmsd.eval.datasets import (
    load_examples,
    load_gsm8k_demonstrations,
    load_gsm8k_train,
    make_gsm8k_message,
    make_user_message,
)
from dlmsd.eval.gsm8k import extract_answer, is_correct
from dlmsd.eval.metrics import summarize_samples
from dlmsd.utils.seed import seed_everything
from dlmsd.utils.config import perf_options


LOGGER = logging.getLogger(__name__)


def _git_state(root: Path) -> str:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    changed = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return f"{commit}\nworking_tree_dirty={bool(changed)}\n"


def _special_token_ids(tokenizer: Any, config: dict[str, Any]) -> tuple[set[int], int]:
    expected_eos = int(config["model"]["expected_eos_id"])
    expected_eot = int(config["model"]["expected_eot_id"])
    eos_id = tokenizer.eos_token_id
    if eos_id != expected_eos:
        raise AssertionError(f"Tokenizer EOS id {eos_id} != expected {expected_eos}")

    eot_candidates = {
        tokenizer.convert_tokens_to_ids(token) for token in ("<|eot_id|>", "<|im_end|>")
    }
    eot_candidates.discard(tokenizer.unk_token_id)
    if expected_eot not in eot_candidates:
        raise AssertionError(
            f"Tokenizer EOT ids {sorted(eot_candidates)} do not include expected {expected_eot}"
        )
    if tokenizer.convert_tokens_to_ids("<|mdm_mask|>") not in {
        int(config["model"]["mask_id"]),
        tokenizer.unk_token_id,
    }:
        LOGGER.info("Model mask id is configured as %s", config["model"]["mask_id"])
    return {expected_eos, expected_eot}, expected_eos


def _prompt_ids(
    tokenizer: Any,
    example: dict[str, Any],
    dataset: str,
    demonstrations: list[dict[str, Any]] | None = None,
) -> list[int]:
    user_message = (
        make_gsm8k_message(example, demonstrations)
        if dataset == "gsm8k" and demonstrations is not None
        else make_user_message(example, dataset)
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(text, add_special_tokens=False).input_ids


def _load_model(config: dict[str, Any]) -> tuple[Any, Any, set[int], int]:
    model_info = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_info["name"], trust_remote_code=True
    )
    special_ids, eos_id = _special_token_ids(tokenizer, config)
    dtype = getattr(torch, model_info["dtype"])
    model_config = LLaDAConfig.from_pretrained(model_info["name"])
    model = LLaDAModelLM.from_pretrained(
        model_info["name"],
        config=model_config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(torch.device(model_info["device"]))
    model.eval()
    return model, tokenizer, special_ids, eos_id


def _make_drafter(model: Any, config: dict[str, Any]) -> TreeDrafter | None:
    drafter_config = config.get("drafter", {})
    if not drafter_config.get("enabled", False):
        return None
    return TreeDrafter(
        int(model.config.vocab_size),
        drafter_config,
        int(config["model"]["mask_id"]),
        fast_ema=config.get("perf", {}).get("fast_ema", False),
    )


def _score(dataset: str, example: dict[str, Any], output_text: str) -> bool:
    if dataset == "gsm8k":
        return is_correct(extract_answer(output_text), example["gold"])
    if dataset == "humaneval":
        return humaneval_correct(example, output_text)
    return False


def table_digest(tables):
    digest = hashlib.sha256()
    for name in ("S", "Pd", "S_acc", "Pd_acc", "S_prob", "Pd_prob"):
        array = getattr(tables, name)
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


@contextmanager
def sdp_context(config, *, strict_efficient: bool = False):
    cuda = torch.backends.cuda
    loaded = cuda.mem_efficient_sdp_enabled()
    loaded_flash = cuda.flash_sdp_enabled()
    loaded_math = cuda.math_sdp_enabled()
    loaded_cudnn = (
        cuda.cudnn_sdp_enabled() if hasattr(cuda, "cudnn_sdp_enabled") else None
    )
    setting = perf_options(config)["efficient_sdp"]
    try:
        if setting is not None:
            cuda.enable_mem_efficient_sdp(setting)
        if strict_efficient:
            if not torch.cuda.is_available():
                raise RuntimeError("strict efficient SDPA requires CUDA")
            cuda.enable_mem_efficient_sdp(True)
            cuda.enable_flash_sdp(False)
            cuda.enable_math_sdp(False)
            if hasattr(cuda, "enable_cudnn_sdp"):
                cuda.enable_cudnn_sdp(False)
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                info = _sdp_info(loaded, strict_efficient, cuda)
                LOGGER.info("SDPA %s", info)
                yield info
        else:
            info = _sdp_info(loaded, strict_efficient, cuda)
            LOGGER.info("SDPA %s", info)
            yield info
    finally:
        cuda.enable_mem_efficient_sdp(loaded)
        cuda.enable_flash_sdp(loaded_flash)
        cuda.enable_math_sdp(loaded_math)
        if loaded_cudnn is not None and hasattr(cuda, "enable_cudnn_sdp"):
            cuda.enable_cudnn_sdp(loaded_cudnn)


def _sdp_info(loaded, strict_efficient, cuda):
    return dict(
        loaded=loaded,
        effective=cuda.mem_efficient_sdp_enabled(),
        flash=cuda.flash_sdp_enabled(),
        math=cuda.math_sdp_enabled(),
        cudnn=cuda.cudnn_sdp_enabled() if hasattr(cuda, "cudnn_sdp_enabled") else None,
        forced_backend="efficient" if strict_efficient else None,
    )


def run_evaluation(
    config: dict[str, Any],
    root: Path,
    method_path: str | None,
    model_bundle: tuple[Any, Any, set[int], int] | None = None,
    *,
    strict_efficient: bool = False,
) -> Path:
    seed_everything(int(config["eval"]["seed"]))
    dataset_name = config["eval"]["dataset"]
    examples = load_examples(
        dataset_name, config["eval"]["split"], config["eval"]["limit"]
    )
    if not examples:
        raise RuntimeError("The selected dataset split contains no examples")

    evaluation = config["eval"]
    date = datetime.now().strftime("%Y%m%d")
    cache = config["decode"]["cache"]
    method_name = (
        Path(method_path).stem if method_path else config["decode"]["base_rule"]
    )
    tag = config["eval"].get("tag", "")
    suffix = f"_{tag}" if tag else ""
    run_dir = (
        root
        / config["eval"]["out_dir"]
        / f"{date}_{dataset_name}_{method_name}_{cache}{suffix}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "git_commit.txt").write_text(_git_state(root), encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(run_dir / "run.log"), logging.StreamHandler()],
        force=True,
    )

    warmup_count = int(evaluation["warmup"])
    if evaluation["warmup_source"] == "gsm8k_train":
        warm_examples = load_gsm8k_train(int(evaluation["warmup_start"]), warmup_count)
        if len(warm_examples) != warmup_count:
            raise ValueError(
                f"Insufficient GSM8K warmup examples: requested {warmup_count}, got {len(warm_examples)}"
            )
        if len({e["id"] for e in warm_examples}) != warmup_count:
            raise ValueError("GSM8K warmup examples contain duplicate source indices")
        normalize = lambda s: " ".join(s.split())
        main_questions = {normalize(e["question"]) for e in examples if "question" in e}
        if any(normalize(e["question"]) in main_questions for e in warm_examples):
            raise ValueError("GSM8K warmup question overlaps the evaluation set")
        if (
            dataset_name == "gsm8k"
            and evaluation["split"] == "dev"
            and int(evaluation.get("limit") or 200) > 0
        ):
            if (
                int(evaluation["warmup_start"]) < 200
                and int(evaluation["warmup_start"]) + warmup_count > 0
            ):
                raise ValueError(
                    "GSM8K warmup source indices overlap gsm8k dev train[:200]"
                )
    else:
        warm_examples = examples[: min(warmup_count, len(examples))]
    demonstrations = []
    if dataset_name == "gsm8k" and evaluation.get("fewshot", 0):
        demonstrations = load_gsm8k_demonstrations(
            evaluation["fewshot"], evaluation["fewshot_start"], examples, warm_examples
        )
    model, tokenizer, special_ids, eos_id = model_bundle or _load_model(config)
    with sdp_context(config, strict_efficient=strict_efficient) as info:
        (run_dir / "sdpa.json").write_text(json.dumps(info))
        return _evaluate_loaded(
            config,
            model,
            tokenizer,
            special_ids,
            eos_id,
            examples,
            warm_examples,
            demonstrations,
            run_dir,
            method_name,
        )


def _evaluate_loaded(
    config,
    model,
    tokenizer,
    special_ids,
    eos_id,
    examples,
    warm_examples,
    demonstrations,
    run_dir,
    method_name,
):
    evaluation = config["eval"]
    dataset_name = evaluation["dataset"]
    cache = config["decode"]["cache"]
    warm_cfg = deepcopy(config)
    warm_cfg["drafter"]["reset_tables_per_sample"] = False
    warmup_drafter = _make_drafter(model, warm_cfg)
    warm_nfe = 0
    warm_started = time.perf_counter()
    for example in warm_examples:
        warm_dataset = (
            "gsm8k" if evaluation["warmup_source"] == "gsm8k_train" else dataset_name
        )
        prompt_ids = _prompt_ids(tokenizer, example, warm_dataset)
        _, warm_metrics = generate(
            model,
            prompt_ids,
            warm_cfg,
            tokenizer,
            special_ids,
            eos_id,
            drafter=warmup_drafter,
        )
        warm_nfe += warm_metrics["nfe"]
    warm_seconds = time.perf_counter() - warm_started
    LOGGER.info("Warmup complete for %d samples", len(warm_examples))

    drafter = _make_drafter(model, config)
    if drafter is not None and evaluation["reuse_warmup_tables"]:
        drafter.tables = warmup_drafter.tables.clone()
    if drafter is not None:
        drafter.initial_tables = drafter.tables.clone()

    warm_digest = (
        table_digest(warmup_drafter.tables) if warmup_drafter is not None else None
    )
    warm_summary = None
    if drafter is not None:
        warm_summary = {
            "sha256": table_digest(drafter.tables),
            "warmup_sha256": warm_digest,
            "S_nonempty_rows": int((drafter.tables.S[:, 0] >= 0).sum()),
            "Pd_nonempty_rows": int((drafter.tables.Pd[:, 0] >= 0).sum()),
            "source": evaluation["warmup_source"],
            "n": len(warm_examples),
            "nfe": warm_nfe,
            "time_s": warm_seconds,
        }
        if evaluation["reuse_warmup_tables"] and warm_summary["sha256"] != warm_digest:
            raise AssertionError("Warmup table inheritance digest mismatch")
        (run_dir / "warmup.json").write_text(
            json.dumps(warm_summary, indent=2) + "\n", encoding="utf-8"
        )
    if demonstrations:
        (run_dir / "fewshot.json").write_text(
            json.dumps(
                {
                    "source": "openai/gsm8k train",
                    "count": len(demonstrations),
                    "examples": [
                        {"id": row["id"], "question": row["question"]}
                        for row in demonstrations
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    samples: list[dict[str, Any]] = []
    sample_path = run_dir / "samples.jsonl"
    with sample_path.open("w", encoding="utf-8") as output_file:
        for index, example in enumerate(examples):
            prompt_ids = _prompt_ids(tokenizer, example, dataset_name, demonstrations)
            if drafter is not None:
                drafter.reset_sample()
                if (
                    index == 0
                    and evaluation["reuse_warmup_tables"]
                    and table_digest(drafter.tables) != warm_summary["sha256"]
                ):
                    raise AssertionError("Warmup table inheritance digest mismatch")
            output_text, decode_metrics = generate(
                model,
                prompt_ids,
                config,
                tokenizer,
                special_ids,
                eos_id,
                drafter=drafter,
            )
            sample = {
                "id": example["id"],
                "output_text": output_text,
                "correct": _score(dataset_name, example, output_text),
                **decode_metrics,
            }
            samples.append(sample)
            output_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
            output_file.flush()
            if (index + 1) % 10 == 0 or index + 1 == len(examples):
                LOGGER.info("Completed %d/%d samples", index + 1, len(examples))

    summary = summarize_samples(samples, dataset_name, method_name)
    summary["cache"] = cache
    if warm_summary is not None:
        summary["warmup"] = warm_summary
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return run_dir
