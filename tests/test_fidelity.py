from __future__ import annotations

import random

import numpy as np
import torch

from dlmsd.analysis.fidelity import _analyze_snapshot, _make_metrics, _serialize_metrics
from dlmsd.models.llada.configuration_llada import ActivationType, ModelConfig
from dlmsd.models.llada.modeling_llada import LLaDAModel


def _toy_model():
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
    torch.manual_seed(29)
    return LLaDAModel(config).eval()


def test_fidelity_analyzes_exact_ours_and_simsd_distributions():
    mask_id = 63
    model = _toy_model()
    snapshot = {
        "sample_id": "toy",
        "snapshot_index": 0,
        "x": [2, 3, mask_id, mask_id, mask_id, mask_id, mask_id, 4],
        "final": [2, 3, 5, 6, 7, 8, 9, 4],
        "bs": 0,
        "be": 8,
        "gap": [2, 6, 1, 7],
    }

    metrics = _make_metrics()
    result = _analyze_snapshot(
        model,
        snapshot,
        mask_id,
        torch.device("cpu"),
        random.Random(5),
        metrics,
    )

    assert result["draft_count"] == 4
    assert result["simsd_i3_detected"]
    assert len(result["correct"]["ours"]) == 5
    assert len(result["perturbed"]["simsd_chain"]) == 5
    serialized = _serialize_metrics(metrics)
    assert serialized["noise_floor"]["2"]["count"] == 1
