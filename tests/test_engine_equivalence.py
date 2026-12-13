from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from dlmsd.decoding.engine import generate
from dlmsd.models.llada.configuration_llada import ActivationType, ModelConfig
from dlmsd.models.llada.modeling_llada import LLaDAModel
from dlmsd.models.llada.modeling_llada_orig import LLaDAModel as OriginalLLaDAModel
from dlmsd.spec.drafter import TreeDrafter
from dlmsd.utils.config import load_config


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class RecordingModel:
    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def __call__(
        self,
        input_ids,
        position_ids,
        logits_rows,
        past_key_values=None,
        use_cache=False,
        **kwargs,
    ):
        self.calls.append(
            (input_ids.shape[1], 0 if past_key_values is None else past_key_values[0][0].shape[-2])
        )
        logits = torch.zeros((len(logits_rows), 8), device=input_ids.device)
        logits[:, 2] = 10
        present = None
        if use_cache:
            keys = position_ids.to(torch.float32).view(1, 1, -1, 1)
            present = [(keys, keys.clone())]
        return SimpleNamespace(logits=logits, attn_key_values=present)


class Tokenizer:
    def decode(self, tokens, skip_special_tokens=True):
        return ",".join(str(token) for token in tokens)


def _config(cache: str) -> dict:
    return {
        "model": {"device": "cpu", "mask_id": 7},
        "decode": {
            "cache": cache,
            "gen_length": 8,
            "block_length": 4,
            "base_rule": "threshold",
            "tau_base": 2.0,
            "early_stop": False,
        },
    }


def test_engine_supports_none_prefix_and_dual_cache():
    results = {}
    models = {}
    for cache in ("none", "prefix", "dual"):
        model = RecordingModel()
        models[cache] = model
        results[cache] = generate(model, [1, 3], _config(cache), Tokenizer(), set(), 6)

    assert results["none"][0] == results["prefix"][0] == results["dual"][0] == "2,2,2,2,2,2,2,2"
    assert all(result[1]["nfe"] == 8 for result in results.values())
    assert all(result[1]["n_committed"] == 8 for result in results.values())

    assert (10, 0) in models["none"].calls[1:]
    assert (8, 2) in models["prefix"].calls
    assert (4, 6) in models["dual"].calls


def test_small_llada_engine_outputs_match_across_cache_modes():
    config = ModelConfig(
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        n_layers=1,
        mlp_hidden_size=32,
        vocab_size=32,
        embedding_size=32,
        activation_type=ActivationType.silu,
        block_type="llama",
        rope=True,
        max_sequence_length=32,
        attention_dropout=0.0,
        residual_dropout=0.0,
        init_device="cpu",
    )
    torch.manual_seed(19)
    model = LLaDAModel(config).eval()
    outputs = {}
    for cache in ("none", "prefix", "dual"):
        config_dict = _config(cache)
        config_dict["model"]["mask_id"] = 31
        outputs[cache] = generate(
            model, [1, 3], config_dict, Tokenizer(), set(), 6
        )

    assert outputs["none"][0] == outputs["prefix"][0] == outputs["dual"][0]
    assert all(outputs[cache][1]["n_committed"] == 8 for cache in outputs)


@pytest.mark.parametrize("cache", ["none", "prefix", "dual"])
def test_tree_decoder_with_rejections_matches_base_decoder(cache):
    config = ModelConfig(
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        n_layers=1,
        mlp_hidden_size=32,
        vocab_size=32,
        embedding_size=32,
        activation_type=ActivationType.silu,
        block_type="llama",
        rope=True,
        max_sequence_length=128,
        attention_dropout=0.0,
        residual_dropout=0.0,
        init_device="cpu",
    )
    torch.manual_seed(41)
    model = LLaDAModel(config).eval()
    base_config = _config(cache)
    base_config["model"]["mask_id"] = 31
    base_config["decode"].update(gen_length=64, block_length=32)
    tree_config = {
        **base_config,
        "drafter": {
            "enabled": True,
            "layout": "ours",
            "template": [[-1, 0], [0, 0], [1, 0], [2, 0]],
            "tau_spec": 1.01,
            "depth1_rule": "tau_spec",
            "gap_policy": "no_touch",
            "use_left_tree": True,
            "max_extra_tokens": 8,
            "max_trees": 2,
            "table_k": 4,
            "marg_k": 4,
            "cand_source": "mix",
            "w_table": 1.0,
            "w_marg": 1.0,
            "reset_tables_per_sample": False,
        },
    }

    for prompt in ([1, 3], [1, 4, 5], [2, 6]):
        baseline = generate(model, list(prompt), base_config, Tokenizer(), set(), 6)
        drafted = generate(model, list(prompt), tree_config, Tokenizer(), set(), 6)

        assert drafted[0] == baseline[0]
        assert drafted[1]["n_committed"] == baseline[1]["n_committed"] == 64
        assert drafted[1]["tree_steps"] > 0
        assert drafted[1]["tree_commits"] == 0


def test_tree_commits_are_applied_once_to_decode_state():
    config = ModelConfig(
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        n_layers=1,
        mlp_hidden_size=32,
        vocab_size=32,
        embedding_size=32,
        activation_type=ActivationType.silu,
        block_type="llama",
        rope=True,
        max_sequence_length=32,
        attention_dropout=0.0,
        residual_dropout=0.0,
        init_device="cpu",
    )
    torch.manual_seed(47)
    model = LLaDAModel(config).eval()
    tree_config = _config("none")
    tree_config["model"]["mask_id"] = 31
    tree_config["debug"] = {"profile": True, "check_invariants": True}
    tree_config["drafter"] = {
        "enabled": True,
        "layout": "ours",
        "template": [[-1, 0], [0, 0], [1, 0], [2, 0]],
        "tau_spec": 0.0,
        "depth1_rule": "tau_spec",
        "gap_policy": "no_touch",
        "use_left_tree": False,
        "max_extra_tokens": 8,
        "max_trees": 2,
        "table_k": 4,
        "marg_k": 4,
        "cand_source": "mix",
        "w_table": 1.0,
        "w_marg": 1.0,
        "reset_tables_per_sample": False,
    }

    _, metrics = generate(model, [1, 3], tree_config, Tokenizer(), set(), 6)

    assert metrics["tree_commits"] > 0
    assert metrics["n_committed"] == 8
    assert metrics["base_commits"] + metrics["tree_commits"] == 8
    assert len(metrics["trees_per_step"]) == metrics["nfe"]
    assert sum(metrics["internal_nodes_per_step"]) == metrics["tree_nodes"]
    assert sum(metrics["extras_per_forward"]) == metrics["extras"]
    assert sum(count * length for length, count in metrics["walk_added_histogram"].items()) == metrics["tree_commits"]
    assert set(metrics["profile_time_s"]) == {"prepare", "layout", "forward", "readout", "accept", "update"}


@pytest.mark.parametrize("prompt", [[1, 3], [2, 6], [1, 4, 5]])
def test_vanilla_engine_matches_original_low_confidence_generation(prompt):
    config = ModelConfig(
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        n_layers=1,
        mlp_hidden_size=32,
        vocab_size=32,
        embedding_size=32,
        activation_type=ActivationType.silu,
        block_type="llama",
        rope=True,
        max_sequence_length=32,
        attention_dropout=0.0,
        residual_dropout=0.0,
        init_device="cpu",
    )
    torch.manual_seed(29)
    patched = LLaDAModel(config).eval()
    original = OriginalLLaDAModel(config).eval()
    original.load_state_dict(patched.state_dict())
    gen_length = 8
    block_length = 4
    mask_id = 31

    reference = torch.full((1, len(prompt) + gen_length), mask_id, dtype=torch.long)
    reference[0, : len(prompt)] = torch.tensor(prompt)
    with torch.inference_mode():
        for block_start in range(len(prompt), len(prompt) + gen_length, block_length):
            block_end = block_start + block_length
            while torch.any(reference[:, block_start:block_end] == mask_id):
                unresolved = torch.nonzero(reference[0, block_start:block_end] == mask_id).flatten()
                logits = original(reference).logits[0, block_start:block_end].float()
                logits[:, mask_id] = -torch.inf
                log_probs = F.log_softmax(logits.index_select(0, unresolved), dim=-1)
                confidence, token = log_probs.max(dim=-1)
                selected = torch.argmax(confidence)
                reference[0, block_start + unresolved[selected]] = token[selected]

    decoded, _ = generate(
        patched,
        prompt,
        {
            "model": {"device": "cpu", "mask_id": mask_id},
            "decode": {
                "cache": "none",
                "gen_length": gen_length,
                "block_length": block_length,
                "base_rule": "vanilla_top1",
                "tau_base": 0.9,
                "early_stop": False,
            },
        },
        Tokenizer(),
        set(),
        6,
    )

    assert decoded == ",".join(str(token) for token in reference[0, len(prompt) :].tolist())


@pytest.mark.gpu
def test_real_checkpoint_tree_rejection_equivalence():
    from dlmsd.eval.datasets import load_examples
    from dlmsd.eval.runner import _load_model, _prompt_ids

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    checkpoint = Path(os.environ.get("LLADA_CHECKPOINT", ".local-eval/llada"))
    if not checkpoint.is_dir():
        pytest.skip("Set LLADA_CHECKPOINT to the local LLaDA-8B-Instruct checkpoint")

    root = Path(__file__).resolve().parents[1]
    config = load_config(
        "configs/methods/ours.yaml",
        [
            f"model.name={checkpoint.resolve()}",
            f"model.device={os.environ.get('LLADA_DEVICE', 'cuda:0')}",
            "drafter.tau_spec=1.01",
        ],
        root,
    )
    model, tokenizer, special_ids, eos_id = _load_model(config)
    prompts = [
        _prompt_ids(tokenizer, example, "gsm8k")
        for example in load_examples("gsm8k", "dev", 20)
    ]
    assert len(prompts) == 20
    rates = {}
    for cache in ("none", "prefix", "dual"):
        config["decode"]["cache"] = cache
        baseline = dict(config, drafter=dict(config["drafter"], enabled=False))
        drafter = TreeDrafter(
            model.config.vocab_size, config["drafter"], int(config["model"]["mask_id"])
        )
        matches = 0
        for prompt in prompts:
            expected, _ = generate(model, prompt, baseline, tokenizer, special_ids, eos_id)
            actual, metrics = generate(
                model, prompt, config, tokenizer, special_ids, eos_id, drafter=drafter
            )
            assert metrics["tree_commits"] == 0
            assert metrics["tree_steps"] > 0
            matches += int(actual == expected)
        rates[cache] = matches / len(prompts)

    print(f"LLaDA-8B bf16 text agreement by cache mode: {rates}")
    assert all(rate >= 0.95 for rate in rates.values()), rates
