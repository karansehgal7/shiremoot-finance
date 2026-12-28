"""Neural Networks (Elsevier) paper benchmark preparation scaffold.

Scope: Feb-Mar 2027 experimental pipeline for docs/papers/neural_shielded_qmdp_nn.tex.
See docs/papers/neural_nn_plan.md for the full design document.
"""

from __future__ import annotations

__all__ = [
    "SEEDS",
    "REFERENCE_CONFIG",
    "ABLATION_AXES",
]

# Locked seeds per neural_nn_plan.md §5
SEEDS: tuple[int, ...] = (20270201, 20270228, 20270315)

# Locked reference configuration per neural_nn_plan.md §5
REFERENCE_CONFIG: dict[str, object] = {
    "belief_encoder": "gru",
    "belief_hidden_size": 128,
    "belief_layers": 2,
    "challenger_count_G": 8,
    "retrieval_depth_k": 10,
    "calibration_set_size": 1000,
    "quantile_count_N": 100,
    "tier_thresholds": {
        "CRITICAL": 0.95,
        "MATERIAL": 0.85,
        "MODERATE": 0.70,
        "IMMATERIAL": 0.50,
    },
    "shield_layers_enabled": ("icp", "cqr", "entropy", "qr_cvar"),
}

# OAT ablation axes per neural_nn_plan.md §5
ABLATION_AXES: dict[str, list[object]] = {
    "shield_layers": [  # 16 configs: 2^4 on/off
        {"icp": a, "cqr": b, "entropy": c, "qr_cvar": d}
        for a in (True, False)
        for b in (True, False)
        for c in (True, False)
        for d in (True, False)
    ],
    "challenger_count": [4, 8, 16, 32],
    "belief_encoder": ["gru", "lstm", "mamba", "mamba2"],
    "retrieval_depth": [5, 10, 20, 50],
    "calibration_set_size": [500, 1000, 5000, 10000],
    "quantile_count": [51, 100, 200],
    "critical_threshold": [0.90, 0.95, 0.99],
}
