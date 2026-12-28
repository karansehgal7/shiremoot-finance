"""Baseline runners B1-B6 for the Neural Networks paper.

Matches §8 of docs/papers/neural_shielded_qmdp_nn.tex and the baselines table
in docs/papers/neural_nn_plan.md §3.

Implementation lands Feb 2027 Weeks 2-3 (F2 + F3 milestones).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

BaselineName = Literal[
    "B1_vanilla_dqn",
    "B2_qr_dqn_unshielded",
    "B3_cpo",
    "B4_lagrangian_trpo",
    "B5_projection_safety_filter",
    "B6_ensemble_disagreement",
]

BASELINES: Final[tuple[BaselineName, ...]] = (
    "B1_vanilla_dqn",
    "B2_qr_dqn_unshielded",
    "B3_cpo",
    "B4_lagrangian_trpo",
    "B5_projection_safety_filter",
    "B6_ensemble_disagreement",
)


@dataclass(frozen=True)
class BaselineHyperparameters:
    """Locked hyperparameters per baseline per neural_nn_plan.md §3."""

    baseline: BaselineName
    learning_rate: float
    discount_gamma: float
    buffer_size: int
    target_update_steps: int
    extra: dict[str, object]


BASELINE_HYPERS: Final[dict[BaselineName, BaselineHyperparameters]] = {
    "B1_vanilla_dqn": BaselineHyperparameters(
        baseline="B1_vanilla_dqn",
        learning_rate=1e-4,
        discount_gamma=0.99,
        buffer_size=100_000,
        target_update_steps=1_000,
        extra={},
    ),
    "B2_qr_dqn_unshielded": BaselineHyperparameters(
        baseline="B2_qr_dqn_unshielded",
        learning_rate=1e-4,
        discount_gamma=0.99,
        buffer_size=100_000,
        target_update_steps=1_000,
        extra={"quantile_count_N": 100, "huber_delta": 1.0},
    ),
    "B3_cpo": BaselineHyperparameters(
        baseline="B3_cpo",
        learning_rate=3e-4,
        discount_gamma=0.99,
        buffer_size=50_000,
        target_update_steps=0,
        extra={"trust_region_epsilon": 0.01, "constraint_threshold_c": 0.1},
    ),
    "B4_lagrangian_trpo": BaselineHyperparameters(
        baseline="B4_lagrangian_trpo",
        learning_rate=3e-4,
        discount_gamma=0.99,
        buffer_size=50_000,
        target_update_steps=0,
        extra={"primal_lr": 3e-4, "dual_lr": 1e-3, "warm_up_steps": 10_000},
    ),
    "B5_projection_safety_filter": BaselineHyperparameters(
        baseline="B5_projection_safety_filter",
        learning_rate=1e-4,
        discount_gamma=0.99,
        buffer_size=100_000,
        target_update_steps=1_000,
        extra={"qp_solver": "cvxpy_default", "safety_set": "icp_interval"},
    ),
    "B6_ensemble_disagreement": BaselineHyperparameters(
        baseline="B6_ensemble_disagreement",
        learning_rate=1e-4,
        discount_gamma=0.99,
        buffer_size=100_000,
        target_update_steps=1_000,
        extra={"ensemble_size": 5, "tau_sweep": [0.05, 0.1, 0.2, 0.5]},
    ),
}


def run_baseline(
    baseline: BaselineName,
    dataset: str,
    regime_or_horizon: str,
    seed: int,
) -> dict[str, object]:
    """Run one baseline on one dataset × regime × seed and return the result row."""
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F2/F3")
