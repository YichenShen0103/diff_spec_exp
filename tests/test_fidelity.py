from __future__ import annotations

import random

import numpy as np
import torch

from dlmsd.analysis.fidelity import (
    _analyze_snapshot,
    _make_metrics,
    _run_paired_interventions,
    _sample_level_bootstrap,
    _serialize_metrics,
)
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
    perturbed_depth = result["perturbed_depth"]
    perturbed_ours = result["perturbed"]["ours"][perturbed_depth - 1]
    assert perturbed_ours["delta_logp_replacement"] == result["perturbation"][
        "methods"
    ]["ours"]["logp_inflation"]
    assert perturbed_ours["delta_logp_reference"] != perturbed_ours[
        "delta_logp_replacement"
    ]
    assert "actually_changed" in result["perturbation"]
    serialized = _serialize_metrics(metrics)
    perturbed_bucket = serialized["by_method"]["ours"]["perturbed"][
        str(perturbed_depth)
    ]
    assert perturbed_bucket["replacement_token_count"] == 1
    assert perturbed_bucket["mean_delta_logp_replacement"] == perturbed_ours[
        "delta_logp_replacement"
    ]
    assert perturbed_bucket["mean_delta_logp_reference"] == perturbed_ours[
        "delta_logp_reference"
    ]
    assert serialized["noise_floor"]["2"]["count"] == 1
    assert serialized["perturbed_effects"]["ours"][
        "replacement_token_same_as_reference_count"
    ] == int(result["perturbation"]["same_as_reference"])
    assert serialized["perturbed_effects"]["ours"][
        "replacement_token_changed_count"
    ] == int(result["perturbation"]["actually_changed"])
    repeated_snapshot = {**result, "snapshot_index": 1}
    bootstrap = _sample_level_bootstrap(
        [result, repeated_snapshot],
        seed=13,
        replicates=100,
    )
    sample_metric = bootstrap["by_method"]["ours"]["correct"]["1"][
        "mean_kl_exact_to_layout"
    ]
    assert sample_metric["sample_count"] == 1
    assert sample_metric["snapshot_observations"] == 2
    assert sample_metric["bootstrap_95ci"][0] == sample_metric["bootstrap_95ci"][1]


def test_paired_interventions_do_not_change_non_path_readouts():
    mask_id = 63
    model = _toy_model()
    snapshot = {
        "sample_id": "paired-toy",
        "snapshot_index": 0,
        "x": [2, 3, mask_id, mask_id, mask_id, mask_id, mask_id, 4],
        "final": [2, 3, 5, 6, 7, 8, 9, 4],
        "bs": 0,
        "be": 8,
        "gap": [2, 6, 1, 7],
    }

    result = _run_paired_interventions(
        model,
        snapshot,
        mask_id,
        torch.device("cpu"),
    )

    assert result["dtype"] == "torch.float32"
    assert set(result["cases"]) == {
        "current_depth1",
        "sibling_depth1",
        "current_depth2",
        "sibling_depth3",
        "opposite_direction_tree",
        "left_tree_q_isolated_from_right_tree",
    }
    depth1 = result["cases"]["current_depth1"]
    assert depth1["readout_kind"] == "base"
    assert depth1["readout_tree"] is None
    assert depth1["readout_depth"] == 1
    left_tree = result["cases"]["left_tree_q_isolated_from_right_tree"]
    assert left_tree["readout_kind"] == "q"
    assert left_tree["readout_tree"] == 1
    assert left_tree["readout_node"] == 0
    assert left_tree["changed_tree"] == 0
    for case in result["cases"].values():
        assert case["intervention"]["max_abs_probability_delta"] <= 1e-7
        assert case["intervention"]["kl_baseline_to_candidate"] <= 1e-10
        assert not case["intervention"]["top1_changed"]
