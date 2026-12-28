"""BUSN9860 (Taiwanese Bankruptcy) adapter for Neural Networks paper experiments.

Wraps the Slice 10 feature extractor from `shiremoot_finance.data.busn9860` as a
`torch.utils.data.Dataset` with the 3 temporal regimes locked in
`docs/papers/neural_nn_plan.md` §2.1.

Implementation lands Feb 2027 Week 1 (F1 milestone).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import torch
    from torch.utils.data import Dataset

# Regime boundaries locked per neural_nn_plan.md §2.1
REGIME_YEAR_SPLITS: Final[dict[str, tuple[int, int]]] = {
    "R1_pre_crisis": (1999, 2006),
    "R2_crisis": (2007, 2010),
    "R3_post_crisis": (2011, 2018),
}

# Within-regime train/cal/test split ratios (label-stratified)
TRAIN_RATIO: Final[float] = 0.70
CALIBRATION_RATIO: Final[float] = 0.15
TEST_RATIO: Final[float] = 0.15

SPLIT_SEED: Final[int] = 20270201


@dataclass(frozen=True)
class BUSN9860Split:
    """One regime × one split name's indices and summary statistics.

    Hash-anchored for reproducibility; the `sha256_fixture` is written to
    `tests/integration/fixtures/reference_nn_busn9860.json` and verified every
    run before experiments proceed.
    """

    regime: str
    split: str  # "train" | "calibration" | "test"
    firm_year_ids: tuple[str, ...]
    n_total: int
    n_positive: int
    positive_rate: float
    sha256_fixture: str  # of the sorted firm_year_ids tuple

    def __post_init__(self) -> None:
        if self.regime not in REGIME_YEAR_SPLITS:
            raise ValueError(f"unknown regime: {self.regime}")
        if self.split not in {"train", "calibration", "test"}:
            raise ValueError(f"unknown split: {self.split}")


def load_busn9860_regime_split(
    regime: str,
    split: str,
) -> "Dataset[tuple[torch.Tensor, torch.Tensor]]":
    """Load the BUSN9860 regime × split as a torch Dataset.

    Feb 2027 implementation note: delegate feature extraction to
    `shiremoot_finance.data.busn9860.load_features(...)` and wrap the resulting
    arrays in a `TensorDataset`. All seeding is SPLIT_SEED; downstream training
    seeding comes from `SEEDS` in `__init__.py`.
    """
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F1 milestone")


def verify_split_fixture(regime: str, split: str) -> bool:
    """Verify the on-disk split matches the hash-anchored fixture.

    Called at the top of every experiment to catch silent data drift.
    """
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F1 milestone")
