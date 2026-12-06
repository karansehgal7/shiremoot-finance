"""
Shiremoot Finance — Pillar B: Regime Splitter (Slice 10 Commit 8).

Splits a dataset into (pre-stress, stress, post-stress) regime windows
for champion-vs-challenger evaluation under SS1/23 Principle 3
conservatism-in-use. Three split modes:

  - BY_TIME_INDEX:  ordered time column, fixed cut-points
  - BY_SYNTHETIC_REGIME_LABELS: pre-assigned regime labels per row
  - BY_DRIFT_BREAKPOINTS:       inferred from drift-detector breakpoints

Hook: feeds `empirical_runner.EmpiricalRunner`, which runs the
champion + challenger on each regime split and writes a
per-regime verdict JSON for the Slice 10 paper §Results.

References:
    - Roadmap: docs/shiremoot_finance_slice_8_commit_roadmap.md v2.2 §7 Slice 10 Commit 8
    - PRA SS1/23 Principle 3 (conservatism-in-use)
    - Commit 7 drift_detector (breakpoint inference)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

import numpy as np


class RegimeSplitMode(str, Enum):
    """How the splitter decides regime boundaries."""

    BY_TIME_INDEX = "BY_TIME_INDEX"
    BY_SYNTHETIC_REGIME_LABELS = "BY_SYNTHETIC_REGIME_LABELS"
    BY_DRIFT_BREAKPOINTS = "BY_DRIFT_BREAKPOINTS"


@dataclass(frozen=True)
class RegimeWindow:
    """
    One regime slice of the dataset.

    Attributes:
        regime_name:   Human-readable name (e.g. "pre_stress", "stress", "post_stress").
        indices:       Row indices into the parent dataset belonging to this regime.
        n_samples:     len(indices).
        positive_fraction: fraction of y == 1 within this window.
    """

    regime_name: str
    indices: np.ndarray
    n_samples: int
    positive_fraction: float


class RegimeSplitter:
    """
    Produce RegimeWindow splits over a dataset.

    Args:
        mode:            RegimeSplitMode governing which `split()` arg is required.
        regime_names:    Ordered names, len == n_regimes (default 3).
    """

    def __init__(
        self,
        mode: RegimeSplitMode,
        regime_names: Optional[Sequence[str]] = None,
    ) -> None:
        if not isinstance(mode, RegimeSplitMode):
            raise ValueError(
                f"mode must be a RegimeSplitMode, got {mode!r}"
            )
        self.mode = mode
        self.regime_names: tuple[str, ...] = (
            tuple(regime_names)
            if regime_names is not None
            else ("pre_stress", "stress", "post_stress")
        )
        if len(self.regime_names) < 2:
            raise ValueError(
                f"Need at least 2 regime_names, got {len(self.regime_names)}"
            )
        if len(set(self.regime_names)) != len(self.regime_names):
            raise ValueError(
                f"regime_names must be unique, got {self.regime_names}"
            )

    def split(
        self,
        y: np.ndarray,
        *,
        time_index: Optional[np.ndarray] = None,
        regime_labels: Optional[np.ndarray] = None,
        breakpoints: Optional[Sequence[int]] = None,
    ) -> list[RegimeWindow]:
        """
        Produce regime windows. Which kwarg is required depends on `mode`.

        BY_TIME_INDEX:              time_index required (orders rows → cut
                                    into equal-count windows per regime_names).
        BY_SYNTHETIC_REGIME_LABELS: regime_labels required (per-row integer in
                                    range(len(regime_names))).
        BY_DRIFT_BREAKPOINTS:       breakpoints required (len == n_regimes - 1).
        """
        y_arr = np.asarray(y, dtype=np.int32).ravel()
        n = len(y_arr)
        if n < len(self.regime_names):
            raise ValueError(
                f"Need at least {len(self.regime_names)} rows, got {n}"
            )

        if self.mode is RegimeSplitMode.BY_TIME_INDEX:
            if time_index is None:
                raise ValueError(
                    "BY_TIME_INDEX mode requires `time_index` kwarg"
                )
            idx_order = np.argsort(np.asarray(time_index).ravel())
            return self._equal_count_split(y_arr, idx_order)

        if self.mode is RegimeSplitMode.BY_SYNTHETIC_REGIME_LABELS:
            if regime_labels is None:
                raise ValueError(
                    "BY_SYNTHETIC_REGIME_LABELS mode requires "
                    "`regime_labels` kwarg"
                )
            return self._labels_split(y_arr, np.asarray(regime_labels))

        if self.mode is RegimeSplitMode.BY_DRIFT_BREAKPOINTS:
            if breakpoints is None:
                raise ValueError(
                    "BY_DRIFT_BREAKPOINTS mode requires `breakpoints` kwarg"
                )
            return self._breakpoints_split(y_arr, breakpoints)

        raise ValueError(f"Unhandled mode: {self.mode}")  # pragma: no cover

    # ---- Internal splitters ----

    def _equal_count_split(
        self, y: np.ndarray, idx_order: np.ndarray
    ) -> list[RegimeWindow]:
        n = len(y)
        n_regimes = len(self.regime_names)
        cuts = np.linspace(0, n, n_regimes + 1, dtype=int)
        windows: list[RegimeWindow] = []
        for i, name in enumerate(self.regime_names):
            start, end = cuts[i], cuts[i + 1]
            indices = idx_order[start:end]
            windows.append(self._make_window(name, indices, y))
        return windows

    def _labels_split(
        self, y: np.ndarray, labels: np.ndarray
    ) -> list[RegimeWindow]:
        labels = labels.ravel()
        if len(labels) != len(y):
            raise ValueError(
                f"regime_labels len {len(labels)} != y len {len(y)}"
            )
        unique = sorted(np.unique(labels).tolist())
        if unique != list(range(len(self.regime_names))):
            raise ValueError(
                f"regime_labels must take values in "
                f"range({len(self.regime_names)}); got unique={unique}"
            )
        windows: list[RegimeWindow] = []
        for i, name in enumerate(self.regime_names):
            indices = np.where(labels == i)[0]
            windows.append(self._make_window(name, indices, y))
        return windows

    def _breakpoints_split(
        self, y: np.ndarray, breakpoints: Sequence[int]
    ) -> list[RegimeWindow]:
        bps = sorted(set(int(b) for b in breakpoints))
        n = len(y)
        if len(bps) != len(self.regime_names) - 1:
            raise ValueError(
                f"Need {len(self.regime_names) - 1} breakpoints for "
                f"{len(self.regime_names)} regimes, got {len(bps)}"
            )
        for b in bps:
            if not 0 < b < n:
                raise ValueError(
                    f"Breakpoint {b} out of range (0, {n})"
                )
        cuts = [0, *bps, n]
        windows: list[RegimeWindow] = []
        for i, name in enumerate(self.regime_names):
            indices = np.arange(cuts[i], cuts[i + 1])
            windows.append(self._make_window(name, indices, y))
        return windows

    @staticmethod
    def _make_window(
        name: str, indices: np.ndarray, y: np.ndarray
    ) -> RegimeWindow:
        if len(indices) == 0:
            raise ValueError(f"Regime '{name}' has 0 samples — bad split")
        pf = float(y[indices].mean()) if len(indices) else 0.0
        return RegimeWindow(
            regime_name=name,
            indices=indices,
            n_samples=len(indices),
            positive_fraction=pf,
        )


__all__ = [
    "RegimeSplitMode",
    "RegimeWindow",
    "RegimeSplitter",
]
