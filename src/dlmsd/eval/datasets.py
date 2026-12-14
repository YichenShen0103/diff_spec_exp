from __future__ import annotations

from pathlib import Path
from typing import Any


def load_examples(name: str, split: str, limit: int | None = None) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies to load benchmark datasets") from exc

    if name == "gsm8k":
        if split == "dev":
            dataset = load_dataset("openai/gsm8k", "main", split="train[:200]")
        elif split == "test":
            dataset = load_dataset("openai/gsm8k", "main", split="test")
        else:
            raise ValueError("GSM8K split must be 'dev' or 'test'")
        examples = [
            {
                "id": f"gsm8k-{split}-{index}",
                "question": row["question"],
                "answer": row["answer"],
                "gold": row["answer"].split("####")[-1].strip(),
            }
            for index, row in enumerate(dataset)
        ]
    elif name == "humaneval":
        if split not in {"test", "dev"}:
            raise ValueError("HumanEval has a single test split")
        try:
            dataset = load_dataset("openai/openai_humaneval", split="test")
        except (ConnectionError, OSError):
            # Use the standard Hugging Face Hub snapshot when the Hub is offline.
            cache_root = Path.home() / ".cache/huggingface/hub/datasets--openai--openai_humaneval/snapshots"
            parquet_files = sorted(cache_root.glob("*/openai_humaneval/test-*.parquet"))
            if not parquet_files:
                raise
            dataset = load_dataset("parquet", data_files=str(parquet_files[-1]), split="train")
        examples = [
            {
                "id": row["task_id"],
                "prompt": row["prompt"],
                "test": row["test"],
                "entry_point": row["entry_point"],
            }
            for row in dataset
        ]
    elif name == "mbpp":
        dataset = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        examples = [
            {
                "id": str(row.get("task_id", index)),
                "question": row["text"],
                "test": "\n".join(row["test_list"]),
                "entry_point": row.get("test_setup_code", ""),
            }
            for index, row in enumerate(dataset)
        ]
    else:
        raise ValueError(f"Unsupported dataset {name!r}")

    if limit is not None:
        examples = examples[:limit]
    return examples


def load_gsm8k_train(start: int, count: int) -> list[dict[str, Any]]:
    if count == 0:
        return []
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies to load benchmark datasets") from exc
    dataset = load_dataset("openai/gsm8k", "main", split=f"train[{start}:{start + count}]")
    return [{"id": f"gsm8k-train-{start + i}", "question": row["question"], "answer": row["answer"], "gold": row["answer"].split("####")[-1].strip()} for i, row in enumerate(dataset)]


def load_gsm8k_demonstrations(count, start, examples, warm_examples):
    from datasets import load_dataset

    excluded = examples + warm_examples
    excluded_text = {" ".join(row["question"].split()) for row in excluded}
    # Dev IDs refer to the first 200 rows of train.
    excluded_ids = {row["id"].replace("gsm8k-dev-", "gsm8k-train-") for row in excluded}
    train = load_dataset("openai/gsm8k", "main", split="train")
    selected = []
    for index in range(start, len(train)):
        row = train[index]
        source_id = f"gsm8k-train-{index}"
        question = " ".join(row["question"].split())
        if source_id in excluded_ids or question in excluded_text:
            continue
        selected.append({"id": source_id, "question": row["question"], "answer": row["answer"]})
        excluded_text.add(question)
        if len(selected) == count:
            return selected
    raise ValueError(f"Insufficient disjoint GSM8K training demonstrations from index {start}: need {count}")


def make_user_message(example: dict[str, Any], dataset: str) -> str:
    if dataset == "gsm8k":
        return make_gsm8k_message(example)
    if dataset == "humaneval":
        return (
            "Complete the following Python function. Put the complete function "
            "(including the signature) in a single ```python code block.\n\n"
            f"```python\n{example['prompt']}\n```"
        )
    if dataset == "mbpp":
        first_assert = example["test"].splitlines()[0] if example["test"] else ""
        return f"{example['question']}\n{first_assert}"
    raise ValueError(f"Unsupported dataset {dataset!r}")


def make_gsm8k_message(example: dict[str, Any], demonstrations: list[dict[str, Any]] | None = None) -> str:
    if not demonstrations:
        return (
            f"{example['question']}\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
        )
    parts = []
    for demonstration in demonstrations or []:
        parts.append(f"Question: {demonstration['question']}\nAnswer: {demonstration['answer']}")
    parts.append(
        f"Question: {example['question']}\n"
        "Let's think step by step. Put your final answer within \\boxed{}.\nAnswer:"
    )
    return "\n\n".join(parts)
