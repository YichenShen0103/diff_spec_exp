from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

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
    kv: Any = None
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
    if decode["cache"] != "none":
        raise NotImplementedError("Prefix and dual cache support is delivered in milestone M1")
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
            output = model(input_ids=state.x_gpu)
            state.nfe += 1
            logits = output.logits[0, state.bs:state.be].float()
            logits[:, logits_mask_id] = -torch.inf
            unresolved_np = np.flatnonzero(state.x[state.bs:state.be] == mask_id)
            unresolved = torch.as_tensor(unresolved_np, device=device, dtype=torch.long)
            probabilities = torch.softmax(logits.index_select(0, unresolved), dim=-1)
            confidence, token_ids = probabilities.max(dim=-1)
            selected, chosen_tokens = choose_commits(
                token_ids,
                confidence,
                decode["base_rule"],
                float(decode["tau_base"]),
            )
            selected_cpu, tokens_cpu = torch.stack((selected, chosen_tokens)).cpu().unbind(0)
            absolute = state.bs + unresolved_np[selected_cpu.numpy()]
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
