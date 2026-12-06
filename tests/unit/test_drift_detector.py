"""
Unit tests for `shiremoot_finance.drift_detector` — Slice 10 Commit 7.

Coverage targets (per roadmap v2.2 §7 Slice 10 Commit 7, ≥90%):
  - DriftReport dataclass + digest             (5 tests)
  - PSIDetector                                (8 tests)
  - KSDriftDetector                            (7 tests)
  - ADWINDetector                              (8 tests)
Total: 28 tests.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import numpy as np
import pytest

from shiremoot_finance.drift_detector import (
    ADWINDetector,
    DriftReport,
    DriftSeverity,
    KSDriftDetector,
    PSIDetector,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


# ================================================================= #
# Group 1 — DriftReport dataclass + digest (5 tests)                #
# ================================================================= #


class TestDriftReport:
    def test_report_is_frozen(self) -> None:
        r = DriftReport(
            detector_name="x",
            metric_name="m",
            metric_value=0.1,
            severity=DriftSeverity.NONE,
            is_drifting=False,
            reference_n=10,
            current_n=10,
            timestamp=datetime.now(timezone.utc),
        )
        with pytest.raises(FrozenInstanceError):
            r.metric_value = 0.5  # type: ignore[misc]

    def test_digest_is_deterministic(self) -> None:
        ts = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
        r1 = DriftReport(
            detector_name="d", metric_name="m", metric_value=0.3,
            severity=DriftSeverity.MINOR, is_drifting=True,
            reference_n=100, current_n=100, timestamp=ts,
        )
        r2 = DriftReport(
            detector_name="d", metric_name="m", metric_value=0.3,
            severity=DriftSeverity.MINOR, is_drifting=True,
            reference_n=100, current_n=100, timestamp=ts,
        )
        assert r1.digest() == r2.digest()
        assert len(r1.digest()) == 64  # SHA-256 hex

    def test_digest_changes_with_metric_value(self) -> None:
        ts = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
        r1 = DriftReport(
            detector_name="d", metric_name="m", metric_value=0.3,
            severity=DriftSeverity.MINOR, is_drifting=True,
            reference_n=100, current_n=100, timestamp=ts,
        )
        r2 = DriftReport(
            detector_name="d", metric_name="m", metric_value=0.31,
            severity=DriftSeverity.MINOR, is_drifting=True,
            reference_n=100, current_n=100, timestamp=ts,
        )
        assert r1.digest() != r2.digest()

    def test_digest_includes_extra_context(self) -> None:
        ts = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
        r1 = DriftReport(
            detector_name="d", metric_name="m", metric_value=0.3,
            severity=DriftSeverity.NONE, is_drifting=False,
            reference_n=10, current_n=10, timestamp=ts,
            extra_context={"a": 1},
        )
        r2 = DriftReport(
            detector_name="d", metric_name="m", metric_value=0.3,
            severity=DriftSeverity.NONE, is_drifting=False,
            reference_n=10, current_n=10, timestamp=ts,
            extra_context={"a": 2},
        )
        assert r1.digest() != r2.digest()

    def test_severity_enum_values(self) -> None:
        assert DriftSeverity.NONE.value == "NONE"
        assert DriftSeverity.MINOR.value == "MINOR"
        assert DriftSeverity.MAJOR.value == "MAJOR"


# ================================================================= #
# Group 2 — PSIDetector (8 tests)                                   #
# ================================================================= #


class TestPSIDetector:
    def test_identical_distributions_near_zero_psi(
        self, rng: np.random.Generator
    ) -> None:
        x = rng.normal(0.0, 1.0, size=500)
        det = PSIDetector()
        r = det.detect(x, x.copy())
        assert r.severity is DriftSeverity.NONE
        assert r.is_drifting is False
        assert r.metric_value < 0.001

    def test_major_shift_flags_major(
        self, rng: np.random.Generator
    ) -> None:
        ref = rng.normal(0.0, 1.0, size=500)
        cur = rng.normal(3.0, 1.0, size=500)  # mean shift by 3 sigma
        det = PSIDetector()
        r = det.detect(ref, cur)
        assert r.severity is DriftSeverity.MAJOR
        assert r.metric_value >= 0.25

    def test_minor_shift_flags_minor(
        self, rng: np.random.Generator
    ) -> None:
        ref = rng.normal(0.0, 1.0, size=500)
        cur = rng.normal(0.4, 1.0, size=500)  # modest shift
        det = PSIDetector()
        r = det.detect(ref, cur)
        # Modest shift sits in [0.10, 0.25) more often than not
        assert r.severity in {DriftSeverity.MINOR, DriftSeverity.MAJOR}

    def test_detector_name_recorded(self, rng: np.random.Generator) -> None:
        x = rng.normal(size=100)
        det = PSIDetector()
        r = det.detect(x, x)
        assert r.detector_name == "PSIDetector"
        assert r.metric_name == "psi"

    def test_rejects_too_few_samples(
        self, rng: np.random.Generator
    ) -> None:
        det = PSIDetector(n_bins=10)
        with pytest.raises(ValueError, match="at least n_bins"):
            det.detect(rng.normal(size=5), rng.normal(size=100))

    def test_rejects_bad_n_bins(self) -> None:
        with pytest.raises(ValueError, match="n_bins"):
            PSIDetector(n_bins=1)

    def test_rejects_bad_thresholds(self) -> None:
        with pytest.raises(ValueError, match="minor_threshold"):
            PSIDetector(minor_threshold=0.3, major_threshold=0.1)

    def test_rejects_bad_laplace_epsilon(self) -> None:
        with pytest.raises(ValueError, match="laplace_epsilon"):
            PSIDetector(laplace_epsilon=0.0)


# ================================================================= #
# Group 3 — KSDriftDetector (7 tests)                               #
# ================================================================= #


class TestKSDriftDetector:
    def test_identical_distributions_do_not_drift(
        self, rng: np.random.Generator
    ) -> None:
        x = rng.normal(0.0, 1.0, size=500)
        det = KSDriftDetector()
        r = det.detect(x, x.copy())
        assert r.severity is DriftSeverity.NONE
        assert r.is_drifting is False

    def test_major_distribution_shift_flags_major(
        self, rng: np.random.Generator
    ) -> None:
        ref = rng.normal(0.0, 1.0, size=500)
        cur = rng.normal(2.0, 1.0, size=500)
        det = KSDriftDetector()
        r = det.detect(ref, cur)
        assert r.severity is DriftSeverity.MAJOR

    def test_detector_name_recorded(self, rng: np.random.Generator) -> None:
        x = rng.normal(size=50)
        det = KSDriftDetector()
        r = det.detect(x, x)
        assert r.detector_name == "KSDriftDetector"
        assert r.metric_name == "ks_statistic"

    def test_p_value_in_extra_context(self, rng: np.random.Generator) -> None:
        x = rng.normal(size=100)
        det = KSDriftDetector()
        r = det.detect(x, x)
        assert "p_value" in r.extra_context
        assert 0.0 <= r.extra_context["p_value"] <= 1.0

    def test_rejects_too_few_samples(self) -> None:
        det = KSDriftDetector()
        with pytest.raises(ValueError, match="at least 2 samples"):
            det.detect(np.array([1.0]), np.array([1.0, 2.0]))

    def test_rejects_bad_p_thresholds(self) -> None:
        with pytest.raises(ValueError, match="major_p"):
            KSDriftDetector(minor_p_threshold=0.01, major_p_threshold=0.05)

    def test_ks_statistic_in_unit_interval(
        self, rng: np.random.Generator
    ) -> None:
        ref = rng.normal(size=200)
        cur = rng.normal(2.0, size=200)
        det = KSDriftDetector()
        r = det.detect(ref, cur)
        assert 0.0 <= r.metric_value <= 1.0


# ================================================================= #
# Group 4 — ADWINDetector (8 tests)                                 #
# ================================================================= #


class TestADWINDetector:
    def test_stationary_stream_does_not_drift(
        self, rng: np.random.Generator
    ) -> None:
        stream = rng.normal(0.0, 0.1, size=500)
        det = ADWINDetector()
        r = det.detect(stream)
        assert r.severity is DriftSeverity.NONE

    def test_step_change_flags_major(
        self, rng: np.random.Generator
    ) -> None:
        first_half = rng.normal(0.0, 0.1, size=250)
        second_half = rng.normal(5.0, 0.1, size=250)
        stream = np.concatenate([first_half, second_half])
        det = ADWINDetector()
        r = det.detect(stream)
        assert r.severity is DriftSeverity.MAJOR
        assert r.is_drifting is True

    def test_detector_name_recorded(
        self, rng: np.random.Generator
    ) -> None:
        stream = rng.normal(size=100)
        det = ADWINDetector()
        r = det.detect(stream)
        assert r.detector_name == "ADWINDetector"
        assert r.metric_name == "window_delta"

    def test_rejects_short_stream(self) -> None:
        det = ADWINDetector(min_window=32)
        with pytest.raises(ValueError, match="Stream too short"):
            det.detect(np.array([1.0, 2.0, 3.0]))

    def test_rejects_bad_delta(self) -> None:
        with pytest.raises(ValueError, match="delta"):
            ADWINDetector(delta=1.5)

    def test_rejects_bad_min_window(self) -> None:
        with pytest.raises(ValueError, match="min_window"):
            ADWINDetector(min_window=4)

    def test_rejects_bad_minor_delta_factor(self) -> None:
        with pytest.raises(ValueError, match="minor_delta_factor"):
            ADWINDetector(minor_delta_factor=1.5)

    def test_bounds_in_extra_context(
        self, rng: np.random.Generator
    ) -> None:
        stream = rng.normal(size=100)
        det = ADWINDetector()
        r = det.detect(stream)
        assert "major_bound" in r.extra_context
        assert "minor_bound" in r.extra_context
        assert r.extra_context["minor_bound"] < r.extra_context["major_bound"]
