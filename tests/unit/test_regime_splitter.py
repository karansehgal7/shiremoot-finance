"""
Unit tests for `shiremoot_finance.regime_splitter` — Slice 10 Commit 8.

Coverage targets: 14 tests across 4 groups.
"""
from __future__ import annotations

import numpy as np
import pytest

from shiremoot_finance.regime_splitter import (
    RegimeSplitMode,
    RegimeSplitter,
)


@pytest.fixture
def y() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 2, size=300).astype(np.int32)


# ================================================================= #
# Group 1 — BY_TIME_INDEX mode (4 tests)                            #
# ================================================================= #


class TestTimeIndexMode:
    def test_equal_count_split_three_regimes(
        self, y: np.ndarray
    ) -> None:
        time_idx = np.arange(len(y))
        s = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        windows = s.split(y, time_index=time_idx)
        assert len(windows) == 3
        sizes = [w.n_samples for w in windows]
        assert sum(sizes) == len(y)
        assert all(abs(s - 100) <= 1 for s in sizes)

    def test_regime_names_default(self, y: np.ndarray) -> None:
        s = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        windows = s.split(y, time_index=np.arange(len(y)))
        assert [w.regime_name for w in windows] == [
            "pre_stress",
            "stress",
            "post_stress",
        ]

    def test_custom_regime_names(self, y: np.ndarray) -> None:
        s = RegimeSplitter(
            RegimeSplitMode.BY_TIME_INDEX,
            regime_names=["q1", "q2", "q3", "q4"],
        )
        windows = s.split(y, time_index=np.arange(len(y)))
        assert len(windows) == 4
        assert [w.regime_name for w in windows] == ["q1", "q2", "q3", "q4"]

    def test_requires_time_index_kwarg(self, y: np.ndarray) -> None:
        s = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        with pytest.raises(ValueError, match="time_index"):
            s.split(y)


# ================================================================= #
# Group 2 — BY_SYNTHETIC_REGIME_LABELS mode (4 tests)               #
# ================================================================= #


class TestSyntheticLabelsMode:
    def test_label_split_three_regimes(self, y: np.ndarray) -> None:
        labels = np.concatenate([
            np.zeros(100), np.ones(100), np.full(100, 2)
        ]).astype(np.int32)
        s = RegimeSplitter(RegimeSplitMode.BY_SYNTHETIC_REGIME_LABELS)
        windows = s.split(y, regime_labels=labels)
        assert len(windows) == 3
        assert [w.n_samples for w in windows] == [100, 100, 100]

    def test_requires_regime_labels_kwarg(
        self, y: np.ndarray
    ) -> None:
        s = RegimeSplitter(RegimeSplitMode.BY_SYNTHETIC_REGIME_LABELS)
        with pytest.raises(ValueError, match="regime_labels"):
            s.split(y)

    def test_rejects_mismatched_labels_length(
        self, y: np.ndarray
    ) -> None:
        s = RegimeSplitter(RegimeSplitMode.BY_SYNTHETIC_REGIME_LABELS)
        with pytest.raises(ValueError, match="len"):
            s.split(y, regime_labels=np.zeros(10, dtype=np.int32))

    def test_rejects_labels_out_of_range(self, y: np.ndarray) -> None:
        s = RegimeSplitter(RegimeSplitMode.BY_SYNTHETIC_REGIME_LABELS)
        # Labels {0, 1, 5} but splitter expects {0, 1, 2}
        labels = np.concatenate([
            np.zeros(100), np.ones(100), np.full(100, 5)
        ]).astype(np.int32)
        with pytest.raises(ValueError, match="range"):
            s.split(y, regime_labels=labels)


# ================================================================= #
# Group 3 — BY_DRIFT_BREAKPOINTS mode (3 tests)                     #
# ================================================================= #


class TestBreakpointsMode:
    def test_breakpoint_split(self, y: np.ndarray) -> None:
        s = RegimeSplitter(RegimeSplitMode.BY_DRIFT_BREAKPOINTS)
        windows = s.split(y, breakpoints=[90, 180])
        assert [w.n_samples for w in windows] == [90, 90, 120]

    def test_requires_breakpoints_kwarg(self, y: np.ndarray) -> None:
        s = RegimeSplitter(RegimeSplitMode.BY_DRIFT_BREAKPOINTS)
        with pytest.raises(ValueError, match="breakpoints"):
            s.split(y)

    def test_rejects_wrong_number_of_breakpoints(
        self, y: np.ndarray
    ) -> None:
        s = RegimeSplitter(RegimeSplitMode.BY_DRIFT_BREAKPOINTS)
        with pytest.raises(ValueError, match="breakpoints"):
            s.split(y, breakpoints=[150])  # 1 breakpoint but 3 regimes


# ================================================================= #
# Group 4 — Constructor + validation (3 tests)                      #
# ================================================================= #


class TestConstructorValidation:
    def test_rejects_non_enum_mode(self) -> None:
        with pytest.raises(ValueError, match="RegimeSplitMode"):
            RegimeSplitter("time")  # type: ignore[arg-type]

    def test_rejects_too_few_regime_names(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            RegimeSplitter(
                RegimeSplitMode.BY_TIME_INDEX, regime_names=["only_one"]
            )

    def test_rejects_duplicate_regime_names(self) -> None:
        with pytest.raises(ValueError, match="unique"):
            RegimeSplitter(
                RegimeSplitMode.BY_TIME_INDEX,
                regime_names=["a", "a", "b"],
            )
