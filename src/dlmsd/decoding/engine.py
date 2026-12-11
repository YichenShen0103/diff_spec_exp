from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from dlmsd.adapter import KVCache, model_forward
from dlmsd.decoding.vanilla import choose_commits


@dataclass
class DecodeState:
    x: np.ndarray
    x_gpu: torch.Tensor
    prompt_len: int
    N: int
    bs: int = 0
    be: int = 0
    step_in_block: int = 0
    nfe: int = 0
    n_committed: int = 0
    kv: Optional[KVCache] = None
    stats: dict[str, Any] = field(default_factory=dict)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def generate(
    model: Any,
    prompt_ids: list[int],
    config: dict[str, Any],
    tokenizer: Any,
    special_ids: set[int],
    eos_id: int,
) -> tuple[str, dict[str, Any]]:
    decode = config["decode"]
    model_config = config["model"]
    if decode["cache"] not in {"none", "prefix", "dual"}:
        raise ValueError(f"Unknown cache mode: {decode['cache']}")
    device = torch.device(model_config["device"])
    mask_id = int(model_config["mask_id"])
    prompt_len = len(prompt_ids)
    total_length = prompt_len + int(decode["gen_length"])
    values = np.full(total_length, mask_id, dtype=np.int64)
    values[:prompt_len] = np.asarray(prompt_ids, dtype=np.int64)
    x_gpu = torch.as_tensor(values, dtype=torch.long, device=device).unsqueeze(0)
    state = DecodeState(values, x_gpu, prompt_len, total_length)
    logits_mask_id = mask_id
    generated_device = device

    _sync(generated_device)
    started = time.perf_counter()
    for block_start in range(prompt_len, total_length, int(decode["block_length"])):
        state.bs = block_start
        state.be = min(block_start + int(decode["block_length"]), total_length)
        state.step_in_block = 0
        while np.any(state.x[state.bs:state.be] == mask_id):
            first = decode["cache"] == "none" or state.step_in_block == 0
            if first:
                fed = list(range(state.N))
            elif decode["cache"] == "prefix":
                fed = list(range(state.bs, state.N))
            else:
                fed = list(range(state.bs, state.be))
            past_kv = None if first else state.kv
            if not first and past_kv is None:
                raise RuntimeError("Cache state is missing after the first block forward")

            fed_gpu = torch.as_tensor(fed, dtype=torch.long, device=device)
            input_ids = state.x_gpu.index_select(1, fed_gpu)
            position_ids = fed_gpu.unsqueeze(0)
            unresolved_np = np.flatnonzero(state.x[state.bs:state.be] == mask_id) + state.bs
            fed_row = {position: row for row, position in enumerate(fed)}
            logits_rows = torch.as_tensor(
                [fed_row[int(position)] for position in unresolved_np], dtype=torch.long, device=device
            )
            use_cache = first and decode["cache"] != "none"
            output = model_forward(
                model,
                input_ids,
                position_ids,
                attn_mask=None,
                past_kv=past_kv,
                use_cache=use_cache,
                logits_rows=logits_rows,
            )
            state.nfe += 1
            if use_cache:
                if output.present is None:
                    raise RuntimeError("use_cache=True did not return present key/value rows")
                if decode["cache"] == "prefix":
                    cache_rows = [row for row, pos in enumerate(fed) if pos < state.bs]
                else:
                    cache_rows = [
                        row for row, pos in enumerate(fed) if pos < state.bs or pos >= state.be
                    ]
                cache_positions = [fed[row] for row in cache_rows]
                state.kv = KVCache.from_present(output.present, cache_rows, cache_positions)

            logits = output.logits.float()
            logits[:, logits_mask_id] = -torch.inf
            log_probs = F.log_softmax(logits, dim=-1)
            confidence, token_ids = log_probs.topk(k=1, dim=-1)
            confidence = confidence.squeeze(-1).exp()
            token_ids = token_ids.squeeze(-1)
            selected, chosen_tokens = choose_commits(
                token_ids,
                confidence,
                decode["base_rule"],
                float(decode["tau_base"]),
            )
            selected_cpu, tokens_cpu = torch.stack((selected, chosen_tokens)).cpu().unbind(0)
            absolute = unresolved_np[selected_cpu.numpy()]
            token_values = tokens_cpu.numpy().astype(np.int64, copy=False)
            state.x[absolute] = token_values
            absolute_gpu = torch.as_tensor(absolute, device=device, dtype=torch.long)
            token_gpu = torch.as_tensor(token_values, device=device, dtype=torch.long)
            state.x_gpu[0].index_copy_(0, absolute_gpu, token_gpu)
            state.n_committed += len(absolute)
            state.step_in_block += 1

        block_values = state.x[state.bs:state.be]
        if decode["early_stop"] and any(int(token) in special_ids for token in block_values):
            state.x[state.be:] = eos_id
            break

    _sync(generated_device)
    elapsed = time.perf_counter() - started
    generated = state.x[prompt_len:]
    stop = next((index for index, token in enumerate(generated) if int(token) in special_ids), len(generated))
    output_text = tokenizer.decode(generated[:stop].tolist(), skip_special_tokens=True)
    return output_text, {
        "nfe": state.nfe,
        "n_committed": state.n_committed,
        "n_eff": int(stop),
        "time_s": elapsed,
    }
