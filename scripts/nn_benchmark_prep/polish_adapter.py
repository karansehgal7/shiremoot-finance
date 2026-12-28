"""Polish Companies Bankruptcy adapter for Neural Networks paper experiments.

Wraps the Slice 10 feature extractor from `shiremoot_finance.data.polish` as a
`torch.utils.data.Dataset` with the 5 year horizons locked in
`docs/papers/neural_nn_plan.md` §2.2.

Implementation lands Feb 2027 Week 1 (F1 milestone).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import torch
    from torch.utils.data import Dataset

HORIZONS: Final[tuple[str, ...]] = ("year_1", "year_2", "year_3", "year_4", "year_5")

TRAIN_RATIO: Final[float] = 0.70
CALIBRATION_RATIO: Final[float] = 0.15
TEST_RATIO: Final[float] = 0.15

SPLIT_SEED: Final[int] = 20270201


@dataclass(frozen=True)
class PolishSplit:
    """One horizon × one split name's indices and summary statistics."""

    horizon: str
    split: str  # "train" | "calibration" | "test"
    firm_ids: tuple[str, ...]
    n_total: int
    n_positive: int
    positive_rate: float
    sha256_fixture: str

    def __post_init__(self) -> None:
        if self.horizon not in HORIZONS:
            raise ValueError(f"unknown horizon: {self.horizon}")
        if self.split not in {"train", "calibration", "test"}:
            raise ValueError(f"unknown split: {self.split}")


def load_polish_horizon_split(
    horizon: str,
    split: str,
) -> "Dataset[tuple[torch.Tensor, torch.Tensor]]":
    """Load the Polish horizon × split as a torch Dataset."""
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F1 milestone")


def verify_horizon_fixture(horizon: str, split: str) -> bool:
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F1 milestone")
