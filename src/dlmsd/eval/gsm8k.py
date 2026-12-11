from __future__ import annotations

import re


def _last_boxed(text: str) -> str | None:
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    for match in reversed(matches):
        start = match.end()
        depth = 1
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index]
    return None


def _normalize_number(value: str) -> str:
    value = value.strip().replace(",", "").replace("$", "")
    return value[:-1] if value.endswith(".") else value


def extract_answer(text: str) -> str | None:
    boxed = _last_boxed(text)
    if boxed is not None:
        return _normalize_number(boxed)
    numbers = re.findall(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)", text)
    return _normalize_number(numbers[-1]) if numbers else None


def is_correct(prediction: str | None, gold: str) -> bool:
    if prediction is None:
        return False
    prediction = _normalize_number(prediction)
    gold = _normalize_number(gold)
    try:
        return abs(float(prediction) - float(gold)) < 1e-6
    except ValueError:
        return prediction == gold
