from __future__ import annotations

import ast
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PERF_FLAGS = ("fast_layout", "fast_ema", "skip_commit_upload", "reuse_mask_bias", "reuse_rope")


def perf_options(config):
    options = config.get("perf", {})
    if not isinstance(options, dict):
        raise ValueError("perf must be a mapping")
    result = dict.fromkeys(PERF_FLAGS, False)
    result["efficient_sdp"] = None
    for key, value in options.items():
        if key not in result or not (type(value) is bool or (key == "efficient_sdp" and value is None)):
            raise ValueError(f"Invalid perf.{key}={value!r}")
        result[key] = value
    return result


def validate_config(config: dict[str, Any]) -> None:
    config["perf"] = perf_options(config)
    d, e = config.get("drafter", {}), config.get("eval", {})
    defaults = {"warmup_source": "eval_prefix", "warmup_start": 200, "reuse_warmup_tables": False}
    for key, value in defaults.items(): e.setdefault(key, value)
    defaults = {"depth1_source": "inherit", "table_update": "replace", "ema_new_weight": 0.2, "mix_scoring": "rank"}
    for key, value in defaults.items(): d.setdefault(key, value)
    def require(ok, field, value):
        if not ok: raise ValueError(f"Invalid {field}={value!r}")
    require(e["warmup_source"] in {"eval_prefix", "gsm8k_train"}, "eval.warmup_source", e["warmup_source"])
    require(isinstance(e["warmup_start"], int) and e["warmup_start"] >= 0, "eval.warmup_start", e["warmup_start"])
    require(isinstance(e["warmup"], int) and e["warmup"] >= 0, "eval.warmup", e["warmup"])
    require(isinstance(e.get("fewshot", 0), int) and e.get("fewshot", 0) >= 0, "eval.fewshot", e.get("fewshot", 0))
    require(isinstance(e.get("fewshot_start", 0), int) and e.get("fewshot_start", 0) >= 0, "eval.fewshot_start", e.get("fewshot_start", 0))
    for key in ("table_k", "marg_k"):
        require(isinstance(d.get(key), int) and d[key] > 0, f"drafter.{key}", d.get(key))
    require(d["depth1_source"] in {"inherit", "marg"}, "drafter.depth1_source", d["depth1_source"])
    require(d["table_update"] in {"replace", "ema"}, "drafter.table_update", d["table_update"])
    require(d["mix_scoring"] in {"rank", "probability"}, "drafter.mix_scoring", d["mix_scoring"])
    require(math.isfinite(float(d["ema_new_weight"])) and 0 < float(d["ema_new_weight"]) <= 1, "drafter.ema_new_weight", d["ema_new_weight"])
    if d["mix_scoring"] == "probability":
        wm, wt = float(d.get("w_marg", 0.6)), float(d.get("w_table", 0.4))
        require(math.isfinite(wm) and wm >= 0, "drafter.w_marg", wm)
        require(math.isfinite(wt) and wt >= 0, "drafter.w_table", wt)
        require(abs(wm + wt - 1) <= 1e-6, "drafter.w_marg+w_table", (wm, wt))
        require(d["table_update"] == "replace" or d["table_update"] == "ema", "drafter.table_update", d["table_update"])
    if d["table_update"] == "ema": require(d["mix_scoring"] == "probability", "drafter.table_update/mix_scoring", (d["table_update"], d["mix_scoring"]))
    require(not e["reuse_warmup_tables"] or d.get("enabled", False), "eval.reuse_warmup_tables", e["reuse_warmup_tables"])
    require(not (e["reuse_warmup_tables"] and e["warmup"] > 0 and e["warmup_source"] != "gsm8k_train"), "eval.warmup_source", e["warmup_source"])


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
    validate_config(config)
    return config
