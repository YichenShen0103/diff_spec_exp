from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _parse_override(value: str) -> Any:
    if value.lower() in {"true", "false", "null"}:
        return {"true": True, "false": False, "null": None}[value.lower()]
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def load_config(method_path: str | Path | None, overrides: list[str], root: Path) -> dict[str, Any]:
    config = yaml.safe_load((root / "configs/base.yaml").read_text(encoding="utf-8"))
    if method_path:
        path = Path(method_path)
        if not path.is_absolute():
            path = root / path
        method = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        config = _merge(config, method)

    tree_name = config.get("drafter", {}).get("template")
    named_template_override = False
    for override in overrides:
        if override.startswith("drafter.template="):
            template_value = _parse_override(override.split("=", 1)[1])
            if isinstance(template_value, str):
                tree_name = template_value
                named_template_override = True
            else:
                tree_name = None
    if tree_name:
        tree_path = root / "configs" / "trees" / f"{tree_name}.yaml"
        if not tree_path.is_file():
            raise FileNotFoundError(f"Unknown draft tree template {tree_name!r}")
        config = _merge(config, {"drafter": yaml.safe_load(tree_path.read_text(encoding="utf-8"))})

    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Expected dotted.key=value override, got {override!r}")
        dotted_key, raw_value = override.split("=", 1)
        if dotted_key == "drafter.template" and named_template_override:
            continue
        path = dotted_key.split(".")
        target = config
        for component in path[:-1]:
            target = target.setdefault(component, {})
        target[path[-1]] = _parse_override(raw_value)
    return config
