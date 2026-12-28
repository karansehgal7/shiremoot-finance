"""7-axis OAT ablation driver for the Neural Networks paper.

Matches §9 of docs/papers/neural_shielded_qmdp_nn.tex and the ablation grid in
docs/papers/neural_nn_plan.md §5.

Implementation lands March 2027 (M2-M4 milestones).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import ABLATION_AXES, REFERENCE_CONFIG, SEEDS


@dataclass(frozen=True)
class AblationRun:
    """One cell in the OAT grid: reference config with one axis varied."""

    axis: str
    axis_value: Any
    seed: int
    dataset: str
    regime_or_horizon: str

    @property
    def effective_config(self) -> dict[str, Any]:
        """Return the reference config with `axis` overridden to `axis_value`."""
        cfg = dict(REFERENCE_CONFIG)
        cfg[self.axis] = self.axis_value
        return cfg


def enumerate_oat_runs(
    datasets: tuple[str, ...] = ("busn9860", "polish"),
) -> list[AblationRun]:
    """Enumerate all OAT ablation cells.

    Total count per neural_nn_plan.md §5:
      shield_layers 16 + challenger_count 4 + belief_encoder 4
      + retrieval_depth 4 + calibration_set_size 4 + quantile_count 3
      + critical_threshold 3 = 38 cells
    × 3 seeds × 2 datasets (× regimes averaged inside each dataset) = 228 runs.
    """
    runs: list[AblationRun] = []
    for axis, values in ABLATION_AXES.items():
        for value in values:
            for seed in SEEDS:
                for dataset in datasets:
                    runs.append(
                        AblationRun(
                            axis=axis,
                            axis_value=value,
                            seed=seed,
                            dataset=dataset,
                            regime_or_horizon="_aggregated_",
                        )
                    )
    return runs


def run_ablation_cell(run: AblationRun) -> dict[str, Any]:
    """Execute one ablation cell and return the result row.

    Implementation note (Feb 2027): dispatch on run.axis to call the right
    shielded_qmdp neural component with the overridden config; return the
    standard JSON row schema from neural_nn_plan.md §4.4.
    """
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Mar 2027 M2-M4")


@dataclass
class ReferenceRun:
    """The reference-configuration baseline that OAT runs are compared against."""

    seed: int
    dataset: str
    regime_or_horizon: str
    result_row: dict[str, Any] = field(default_factory=dict)
