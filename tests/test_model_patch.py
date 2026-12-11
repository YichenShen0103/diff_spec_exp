from __future__ import annotations

import os
from pathlib import Path

import torch
import pytest
from transformers import AutoModel

from dlmsd.adapter import KVCache
from dlmsd.models.llada.configuration_llada import ActivationType, LLaDAConfig, ModelConfig
from dlmsd.models.llada.modeling_llada import LLaDAModel
from dlmsd.models.llada.modeling_llada_orig import LLaDAModel as OriginalLLaDAModel
from dlmsd.models.llada.modeling_llada import LLaDAModelLM


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _models() -> tuple[LLaDAModel, OriginalLLaDAModel]:
    config = ModelConfig(
        d_model=32,
        n_heads=4,
        n_kv_heads=4,
        n_layers=2,
        mlp_hidden_size=64,
        vocab_size=64,
        embedding_size=64,
        activation_type=ActivationType.silu,
        block_type="llama",
        rope=True,
        rope_theta=10000.0,
        max_sequence_length=32,
        attention_dropout=0.0,
        residual_dropout=0.0,
        init_device="cpu",
    )
    torch.manual_seed(7)
    patched = LLaDAModel(config).eval()
    original = OriginalLLaDAModel(config).eval()
    original.load_state_dict(patched.state_dict())
    return patched, original


@pytest.fixture
def models():
    return _models()


def test_t1_matches_original_without_mask(models):
    patched, original = models
    tokens = torch.tensor([[2, 9, 17, 4, 33, 11]])
    positions = torch.arange(tokens.shape[1]).unsqueeze(0)

    with torch.inference_mode():
        expected = original(tokens).logits
        actual = patched(tokens, position_ids=positions).logits

    assert torch.max(torch.abs(actual - expected)).item() < 1e-4


def test_t2_permuting_rows_keys_and_positions_only_permutes_outputs(models):
    patched, _ = models
    tokens = torch.tensor([[2, 9, 17, 4, 33, 11]])
    positions = torch.tensor([[5, 1, 4, 0, 3, 2]])
    permutation = torch.tensor([3, 0, 5, 1, 4, 2])
    torch.manual_seed(13)
    mask = torch.rand((1, 1, 6, 6)) > 0.4
    mask[0, 0].fill_diagonal_(True)

    with torch.inference_mode():
        expected = patched(tokens, position_ids=positions, attn_mask=mask).logits
        permuted = patched(
            tokens[:, permutation],
            position_ids=positions[:, permutation],
            attn_mask=mask[:, :, permutation][:, :, :, permutation],
        ).logits

    assert torch.max(torch.abs(permuted - expected[:, permutation])).item() < 1e-4


def test_t3_all_true_mask_matches_none(models):
    patched, _ = models
    tokens = torch.tensor([[2, 9, 17, 4, 33, 11]])
    positions = torch.arange(tokens.shape[1]).unsqueeze(0)
    mask = torch.ones((1, 1, 6, 6), dtype=torch.bool)

    with torch.inference_mode():
        unmasked = patched(tokens, position_ids=positions).logits
        fully_visible = patched(tokens, position_ids=positions, attn_mask=mask).logits

    assert torch.max(torch.abs(fully_visible - unmasked)).item() < 1e-5


def test_t4_cached_prefix_and_suffix_match_full_forward(models):
    patched, _ = models
    tokens = torch.tensor([[2, 9, 17, 4, 33, 11, 6, 28]])
    positions = torch.arange(tokens.shape[1]).unsqueeze(0)
    cached_rows = [0, 1, 6, 7]
    middle_rows = [2, 3, 4, 5]

    with torch.inference_mode():
        full = patched(tokens, position_ids=positions, use_cache=True)
        cache = KVCache.from_present(full.attn_key_values, cached_rows, [0, 1, 6, 7])
        middle = patched(
            tokens[:, middle_rows],
            position_ids=positions[:, middle_rows],
            past_key_values=cache.layers,
            logits_rows=torch.arange(len(middle_rows)),
            use_cache=True,
        )

    expected = full.logits[:, middle_rows].squeeze(0)
    assert torch.max(torch.abs(middle.logits - expected)).item() < 1e-4
    assert middle.attn_key_values[0][0].shape[-2] == len(middle_rows)


def test_t5_duplicate_position_isolation_matches_original_row(models):
    patched, _ = models
    tokens = torch.tensor([[2, 9, 17, 4, 33, 11]])
    positions = torch.arange(tokens.shape[1]).unsqueeze(0)
    duplicate_position = 2
    extended_tokens = torch.cat((tokens, tokens[:, duplicate_position : duplicate_position + 1]), dim=1)
    extended_positions = torch.cat(
        (positions, torch.tensor([[duplicate_position]], dtype=torch.long)), dim=1
    )
    mask = torch.ones((1, 1, 7, 7), dtype=torch.bool)
    mask[:, :, :6, 6] = False
    mask[:, :, 6, duplicate_position] = False

    with torch.inference_mode():
        original_rows = patched(tokens, position_ids=positions).logits
        duplicated = patched(
            extended_tokens,
            position_ids=extended_positions,
            attn_mask=mask,
        ).logits

    assert torch.max(
        torch.abs(duplicated[0, 6] - original_rows[0, duplicate_position])
    ).item() < 1e-4
    assert torch.max(torch.abs(duplicated[0, :6] - original_rows[0])).item() < 1e-4


@pytest.mark.gpu
def test_real_checkpoint_bf16_argmax_matches_original():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    checkpoint = Path(os.environ.get("LLADA_CHECKPOINT", ".local-eval/llada"))
    if not checkpoint.is_dir():
        pytest.skip("Set LLADA_CHECKPOINT to the local LLaDA-8B-Instruct checkpoint")

    device = torch.device("cuda:0")
    config = LLaDAConfig.from_pretrained(str(checkpoint))
    patched = LLaDAModelLM.from_pretrained(
        str(checkpoint),
        config=config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    original = AutoModel.from_pretrained(
        str(checkpoint),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    tokens = torch.tensor([[2, 19, 458, 127, 4096, 11, 233]], device=device)
    positions = torch.arange(tokens.shape[1], device=device).unsqueeze(0)

    with torch.inference_mode():
        expected = original(input_ids=tokens).logits
        actual = patched(
            input_ids=tokens,
            position_ids=positions,
            logits_rows=torch.arange(tokens.shape[1], device=device),
        ).logits

    agreement = (expected.argmax(dim=-1) == actual.argmax(dim=-1)).float().mean().item()
    assert agreement >= 0.999
