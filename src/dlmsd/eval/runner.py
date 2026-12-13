from __future__ import annotations

import json
import logging
import subprocess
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
from dlmsd.eval.datasets import load_examples, make_user_message
from dlmsd.eval.gsm8k import extract_answer, is_correct
from dlmsd.eval.metrics import summarize_samples
from dlmsd.utils.seed import seed_everything


LOGGER = logging.getLogger(__name__)


def _git_state(root: Path) -> str:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    ).stdout.strip()
    changed = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False
    ).stdout.strip()
    return f"{commit}\nworking_tree_dirty={bool(changed)}\n"


def _special_token_ids(tokenizer: Any, config: dict[str, Any]) -> tuple[set[int], int]:
    expected_eos = int(config["model"]["expected_eos_id"])
    expected_eot = int(config["model"]["expected_eot_id"])
    eos_id = tokenizer.eos_token_id
    if eos_id != expected_eos:
        raise AssertionError(f"Tokenizer EOS id {eos_id} != expected {expected_eos}")

    eot_candidates = {
        tokenizer.convert_tokens_to_ids(token)
        for token in ("<|eot_id|>", "<|im_end|>")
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


def _prompt_ids(tokenizer: Any, example: dict[str, Any], dataset: str) -> list[int]:
    user_message = make_user_message(example, dataset)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(text, add_special_tokens=False).input_ids


def _load_model(config: dict[str, Any]) -> tuple[Any, Any, set[int], int]:
    model_info = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_info["name"], trust_remote_code=True)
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
        int(model.config.vocab_size), drafter_config, int(config["model"]["mask_id"])
    )


def _score(dataset: str, example: dict[str, Any], output_text: str) -> bool:
    if dataset == "gsm8k":
        return is_correct(extract_answer(output_text), example["gold"])
    if dataset == "humaneval":
        return humaneval_correct(example, output_text)
    return False


def run_evaluation(
    config: dict[str, Any],
    root: Path,
    method_path: str | None,
    model_bundle: tuple[Any, Any, set[int], int] | None = None,
) -> Path:
    seed_everything(int(config["eval"]["seed"]))
    dataset_name = config["eval"]["dataset"]
    examples = load_examples(dataset_name, config["eval"]["split"], config["eval"]["limit"])
    if not examples:
        raise RuntimeError("The selected dataset split contains no examples")

    date = datetime.now().strftime("%Y%m%d")
    cache = config["decode"]["cache"]
    method_name = Path(method_path).stem if method_path else config["decode"]["base_rule"]
    tag = config["eval"].get("tag", "")
    suffix = f"_{tag}" if tag else ""
    run_dir = root / config["eval"]["out_dir"] / f"{date}_{dataset_name}_{method_name}_{cache}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(_git_state(root), encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(run_dir / "run.log"), logging.StreamHandler()],
        force=True,
    )

    model, tokenizer, special_ids, eos_id = model_bundle or _load_model(config)
    warmup_drafter = _make_drafter(model, config)
    warmup_count = min(int(config["eval"]["warmup"]), len(examples))
    for example in examples[:warmup_count]:
        prompt_ids = _prompt_ids(tokenizer, example, dataset_name)
        generate(
            model,
            prompt_ids,
            config,
            tokenizer,
            special_ids,
            eos_id,
            drafter=warmup_drafter,
        )
    LOGGER.info("Warmup complete for %d samples", warmup_count)

    drafter = _make_drafter(model, config)
    samples: list[dict[str, Any]] = []
    sample_path = run_dir / "samples.jsonl"
    with sample_path.open("w", encoding="utf-8") as output_file:
        for index, example in enumerate(examples):
            prompt_ids = _prompt_ids(tokenizer, example, dataset_name)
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
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return run_dir
