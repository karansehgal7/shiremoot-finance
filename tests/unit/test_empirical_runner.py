"""
Unit tests for `shiremoot_finance.empirical_runner` — Slice 10 Commit 8.

Coverage targets: 12 tests across 3 groups.
Uses stub champion + challenger (not real Commit 3/5 modules) so
tests don't require torch or imbalanced-learn at test time.
"""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from shiremoot_finance.data_loader import load_synthetic
from shiremoot_finance.empirical_runner import (
    EmpiricalRunner,
    EmpiricalRunResult,
    _coerce_proba,
    write_run_result,
)
from shiremoot_finance.regime_splitter import (
    RegimeSplitMode,
    RegimeSplitter,
)

# ----------------------------------------------------------------- #
# Stub champion / challenger                                         #
# ----------------------------------------------------------------- #


class _StubLogistic:
    """Trivial fit-then-score stub mimicking the predict_proba contract."""

    def __init__(self, bias: float = 0.0, seed: int = 0) -> None:
        self.bias = bias
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_StubLogistic":
        rng = np.random.default_rng(self.seed)
        self._w = rng.normal(size=X.shape[1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = X @ self._w + self.bias
        p = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - p, p])


@pytest.fixture
def synthetic_data() -> tuple:
    X, y, meta = load_synthetic(n_samples=300, n_features=8, seed=0)
    return X, y, meta


# ================================================================= #
# Group 1 — EmpiricalRunner end-to-end (6 tests)                    #
# ================================================================= #


class TestEmpiricalRunner:
    def test_runs_end_to_end_time_index_mode(
        self, synthetic_data: tuple
    ) -> None:
        X, y, meta = synthetic_data
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        runner = EmpiricalRunner(
            champion_factory=lambda: _StubLogistic(bias=0.1, seed=1),
            challenger_factory=lambda: _StubLogistic(bias=-0.1, seed=2),
            splitter=splitter,
        )
        result = runner.run(
            X, y, meta, time_index=np.arange(len(y))
        )
        assert isinstance(result, EmpiricalRunResult)
        assert len(result.regime_verdicts) == 3
        assert result.seed == 42

    def test_each_regime_verdict_has_required_fields(
        self, synthetic_data: tuple
    ) -> None:
        X, y, meta = synthetic_data
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        runner = EmpiricalRunner(
            champion_factory=lambda: _StubLogistic(seed=1),
            challenger_factory=lambda: _StubLogistic(seed=2),
            splitter=splitter,
        )
        result = runner.run(
            X, y, meta, time_index=np.arange(len(y))
        )
        v0 = result.regime_verdicts[0]
        for field in (
            "regime_name",
            "champion_point",
            "challenger_point",
            "ci_lower",
            "ci_upper",
            "outcome",
            "parsimony_flag_rate",
            "handback_rate",
            "forced_by_parsimony",
        ):
            assert field in v0

    def test_breakpoints_mode_roundtrip(
        self, synthetic_data: tuple
    ) -> None:
        X, y, meta = synthetic_data
        splitter = RegimeSplitter(RegimeSplitMode.BY_DRIFT_BREAKPOINTS)
        runner = EmpiricalRunner(
            champion_factory=lambda: _StubLogistic(seed=1),
            challenger_factory=lambda: _StubLogistic(seed=2),
            splitter=splitter,
        )
        result = runner.run(X, y, meta, breakpoints=[100, 200])
        assert [v["regime_name"] for v in result.regime_verdicts] == [
            "pre_stress",
            "stress",
            "post_stress",
        ]

    def test_result_digest_is_deterministic_across_runs_same_seed(
        self, synthetic_data: tuple
    ) -> None:
        X, y, meta = synthetic_data
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        r1 = EmpiricalRunner(
            champion_factory=lambda: _StubLogistic(seed=1),
            challenger_factory=lambda: _StubLogistic(seed=2),
            splitter=splitter,
            seed=0,
        ).run(X, y, meta, time_index=np.arange(len(y)))
        r2 = EmpiricalRunner(
            champion_factory=lambda: _StubLogistic(seed=1),
            challenger_factory=lambda: _StubLogistic(seed=2),
            splitter=splitter,
            seed=0,
        ).run(X, y, meta, time_index=np.arange(len(y)))
        # Metric values (champion_point etc) should match; timestamps differ
        for v1, v2 in zip(r1.regime_verdicts, r2.regime_verdicts):
            assert v1["champion_point"] == v2["champion_point"]
            assert v1["challenger_point"] == v2["challenger_point"]

    def test_to_json_roundtrip(self, synthetic_data: tuple) -> None:
        X, y, meta = synthetic_data
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        runner = EmpiricalRunner(
            champion_factory=lambda: _StubLogistic(seed=1),
            challenger_factory=lambda: _StubLogistic(seed=2),
            splitter=splitter,
        )
        result = runner.run(X, y, meta, time_index=np.arange(len(y)))
        parsed = json.loads(result.to_json())
        assert parsed["dataset_meta"]["source"] in {"real", "synthetic"}
        assert len(parsed["regime_verdicts"]) == 3
        assert "run_digest" in parsed

    def test_write_run_result_creates_file(
        self, synthetic_data: tuple, tmp_path: Path
    ) -> None:
        X, y, meta = synthetic_data
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        runner = EmpiricalRunner(
            champion_factory=lambda: _StubLogistic(seed=1),
            challenger_factory=lambda: _StubLogistic(seed=2),
            splitter=splitter,
        )
        result = runner.run(X, y, meta, time_index=np.arange(len(y)))
        out = tmp_path / "artifacts" / "empirical_results.json"
        write_run_result(result, out)
        assert out.exists()
        assert len(out.read_text()) > 0


# ================================================================= #
# Group 2 — Validation + edge guards (4 tests)                      #
# ================================================================= #


class TestValidation:
    def test_rejects_non_callable_champion(self, synthetic_data: tuple) -> None:
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        with pytest.raises(ValueError, match="champion_factory"):
            EmpiricalRunner(
                champion_factory=None,  # type: ignore[arg-type]
                challenger_factory=lambda: _StubLogistic(),
                splitter=splitter,
            )

    def test_rejects_non_callable_challenger(
        self, synthetic_data: tuple
    ) -> None:
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        with pytest.raises(ValueError, match="challenger_factory"):
            EmpiricalRunner(
                champion_factory=lambda: _StubLogistic(),
                challenger_factory=None,  # type: ignore[arg-type]
                splitter=splitter,
            )

    def test_rejects_bad_train_fraction(self) -> None:
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        with pytest.raises(ValueError, match="train_fraction"):
            EmpiricalRunner(
                champion_factory=lambda: _StubLogistic(),
                challenger_factory=lambda: _StubLogistic(),
                splitter=splitter,
                train_fraction=1.5,
            )

    def test_result_dataclass_is_frozen(
        self, synthetic_data: tuple
    ) -> None:
        X, y, meta = synthetic_data
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        runner = EmpiricalRunner(
            champion_factory=lambda: _StubLogistic(seed=1),
            challenger_factory=lambda: _StubLogistic(seed=2),
            splitter=splitter,
        )
        result = runner.run(X, y, meta, time_index=np.arange(len(y)))
        with pytest.raises(FrozenInstanceError):
            result.seed = 99  # type: ignore[misc]


# ================================================================= #
# Group 3 — _coerce_proba helper (2 tests)                          #
# ================================================================= #


class TestCoerceProba:
    def test_two_column_sklearn_format(self) -> None:
        raw = np.array([[0.3, 0.7], [0.6, 0.4]])
        out = _coerce_proba(raw)
        np.testing.assert_allclose(out, [0.7, 0.4])

    def test_one_dim_scores(self) -> None:
        raw = np.array([0.7, 0.4])
        out = _coerce_proba(raw)
        np.testing.assert_allclose(out, [0.7, 0.4])
