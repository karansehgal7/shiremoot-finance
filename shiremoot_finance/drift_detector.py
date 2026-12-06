"""
Shiremoot Finance — Pillar B: Drift Detector (Slice 10 Commit 7).

Three drift-detection primitives for SS1/23 Principle 4 continuous
monitoring:
  - PSIDetector: Population Stability Index (standard risk-industry)
  - KSDriftDetector: Kolmogorov-Smirnov two-sample test
  - ADWINDetector: ADaptive WINdowing for streaming drift

Each produces a `DriftReport` frozen dataclass carrying is_drifting,
severity (NONE/MINOR/MAJOR), the metric value, and a SHA-256 digest
for tamper-evident audit under Finding 1.

Hook: outputs feed `regime_splitter.RegimeSplitter` (Commit 8) when
regime breakpoints must be inferred from streaming score distributions
rather than supplied by a time index.

References:
    - Roadmap: docs/shiremoot_finance_slice_8_commit_roadmap.md v2.2 §7 Slice 10 Commit 7
    - PRA SS1/23 Principle 4 (continuous monitoring)
    - Bifet & Gavaldà 2007 (ADWIN original)
    - Karakoulas 2004 (PSI in credit scoring)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------- #
# Enums + dataclasses                                                     #
# ---------------------------------------------------------------------- #


class DriftSeverity(str, Enum):
    """Severity grading for a DriftReport."""

    NONE = "NONE"
    MINOR = "MINOR"
    MAJOR = "MAJOR"


# Standard PSI thresholds (Karakoulas 2004 + industry convention):
# PSI < 0.10 → stable
# 0.10 <= PSI < 0.25 → minor shift (investigate)
# PSI >= 0.25 → major shift (action required)
PSI_MINOR_THRESHOLD = 0.10
PSI_MAJOR_THRESHOLD = 0.25

# KS test: p-value thresholds for minor/major
KS_MINOR_P_THRESHOLD = 0.05
KS_MAJOR_P_THRESHOLD = 0.01

# ADWIN delta (confidence): lower = stricter detection
ADWIN_DEFAULT_DELTA = 0.002


@dataclass(frozen=True)
class DriftReport:
    """
    Immutable drift-detection result with SHA-256 audit digest.

    Attributes:
        detector_name:     Short name of the detector that produced this.
        metric_name:       The scalar metric ("psi", "ks_statistic", "window_delta").
        metric_value:      Scalar value of the metric.
        severity:          NONE / MINOR / MAJOR.
        is_drifting:       True iff severity != NONE.
        reference_n:       Number of samples in the reference window.
        current_n:         Number of samples in the current window.
        timestamp:         UTC of detection.
        extra_context:     Detector-specific detail (p-value, bin edges, etc.).
    """

    detector_name: str
    metric_name: str
    metric_value: float
    severity: DriftSeverity
    is_drifting: bool
    reference_n: int
    current_n: int
    timestamp: datetime
    extra_context: Mapping[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        """SHA-256 of canonical serialisation (Finding 1 tamper-evidence)."""
        extras = sorted(
            (str(k), str(v)) for k, v in self.extra_context.items()
        )
        serialised = (
            f"{self.detector_name}|"
            f"{self.metric_name}|"
            f"{self.metric_value:.12f}|"
            f"{self.severity.value}|"
            f"{self.is_drifting}|"
            f"{self.reference_n}|"
            f"{self.current_n}|"
            f"{self.timestamp.isoformat()}|"
            f"{extras}"
        )
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------- #
# PSIDetector                                                             #
# ---------------------------------------------------------------------- #


class PSIDetector:
    """
    Population Stability Index detector (credit-risk standard).

    PSI(ref, cur) = sum over bins of (p_cur - p_ref) * ln(p_cur / p_ref)

    Where p_ref, p_cur are the proportion of samples in each bin
    for the reference and current distributions, with Laplace smoothing
    to avoid log-zero.

    Args:
        n_bins:               Number of equal-width quantile bins (default 10).
        minor_threshold:      PSI above which severity is MINOR (default 0.10).
        major_threshold:      PSI above which severity is MAJOR (default 0.25).
        laplace_epsilon:      Small additive smoothing to avoid log-zero.
    """

    def __init__(
        self,
        n_bins: int = 10,
        minor_threshold: float = PSI_MINOR_THRESHOLD,
        major_threshold: float = PSI_MAJOR_THRESHOLD,
        laplace_epsilon: float = 1e-6,
    ) -> None:
        if n_bins < 2:
            raise ValueError(f"n_bins must be at least 2, got {n_bins}")
        if not 0.0 <= minor_threshold < major_threshold:
            raise ValueError(
                f"Require 0 <= minor_threshold ({minor_threshold}) < "
                f"major_threshold ({major_threshold})"
            )
        if laplace_epsilon <= 0.0:
            raise ValueError(
                f"laplace_epsilon must be positive, got {laplace_epsilon}"
            )

        self.n_bins = n_bins
        self.minor_threshold = minor_threshold
        self.major_threshold = major_threshold
        self.laplace_epsilon = laplace_epsilon

    def detect(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> DriftReport:
        """Compute PSI between reference and current distributions."""
        ref = np.asarray(reference, dtype=np.float64).ravel()
        cur = np.asarray(current, dtype=np.float64).ravel()
        if len(ref) < self.n_bins or len(cur) < self.n_bins:
            raise ValueError(
                f"Need at least n_bins={self.n_bins} samples in each; "
                f"got len(reference)={len(ref)}, len(current)={len(cur)}"
            )

        # Bin edges from the reference distribution (quantile-based)
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        edges = np.quantile(ref, quantiles)
        # Guarantee strictly increasing edges to avoid empty bins
        edges = np.unique(edges)
        if len(edges) < 3:
            # Degenerate reference — fall back to one bin below/above median
            edges = np.array([ref.min(), float(np.median(ref)), ref.max()])

        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)

        # Convert to proportions with Laplace smoothing
        p_ref = (ref_counts + self.laplace_epsilon) / (
            ref_counts.sum() + self.laplace_epsilon * len(ref_counts)
        )
        p_cur = (cur_counts + self.laplace_epsilon) / (
            cur_counts.sum() + self.laplace_epsilon * len(cur_counts)
        )

        psi = float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))

        if psi >= self.major_threshold:
            severity = DriftSeverity.MAJOR
        elif psi >= self.minor_threshold:
            severity = DriftSeverity.MINOR
        else:
            severity = DriftSeverity.NONE

        return DriftReport(
            detector_name="PSIDetector",
            metric_name="psi",
            metric_value=psi,
            severity=severity,
            is_drifting=severity is not DriftSeverity.NONE,
            reference_n=len(ref),
            current_n=len(cur),
            timestamp=datetime.now(timezone.utc),
            extra_context={
                "n_bins": self.n_bins,
                "effective_bins": len(edges) - 1,
                "minor_threshold": self.minor_threshold,
                "major_threshold": self.major_threshold,
            },
        )


# ---------------------------------------------------------------------- #
# KSDriftDetector                                                         #
# ---------------------------------------------------------------------- #


class KSDriftDetector:
    """
    Kolmogorov-Smirnov two-sample drift detector.

    H0: reference and current are drawn from the same distribution.
    Rejecting H0 with low p-value indicates drift.

    Args:
        minor_p_threshold: p below this flags MINOR drift (default 0.05).
        major_p_threshold: p below this flags MAJOR drift (default 0.01).
    """

    def __init__(
        self,
        minor_p_threshold: float = KS_MINOR_P_THRESHOLD,
        major_p_threshold: float = KS_MAJOR_P_THRESHOLD,
    ) -> None:
        if not 0.0 < major_p_threshold < minor_p_threshold < 1.0:
            raise ValueError(
                f"Require 0 < major_p ({major_p_threshold}) < "
                f"minor_p ({minor_p_threshold}) < 1"
            )
        self.minor_p_threshold = minor_p_threshold
        self.major_p_threshold = major_p_threshold

    def detect(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> DriftReport:
        """Run two-sample KS test and produce a DriftReport."""
        ref = np.asarray(reference, dtype=np.float64).ravel()
        cur = np.asarray(current, dtype=np.float64).ravel()
        if len(ref) < 2 or len(cur) < 2:
            raise ValueError(
                f"Need at least 2 samples in each; "
                f"got len(reference)={len(ref)}, len(current)={len(cur)}"
            )

        ks_stat, p_value = stats.ks_2samp(ref, cur)
        ks_stat = float(ks_stat)
        p_value = float(p_value)

        if p_value < self.major_p_threshold:
            severity = DriftSeverity.MAJOR
        elif p_value < self.minor_p_threshold:
            severity = DriftSeverity.MINOR
        else:
            severity = DriftSeverity.NONE

        return DriftReport(
            detector_name="KSDriftDetector",
            metric_name="ks_statistic",
            metric_value=ks_stat,
            severity=severity,
            is_drifting=severity is not DriftSeverity.NONE,
            reference_n=len(ref),
            current_n=len(cur),
            timestamp=datetime.now(timezone.utc),
            extra_context={
                "p_value": p_value,
                "minor_p_threshold": self.minor_p_threshold,
                "major_p_threshold": self.major_p_threshold,
            },
        )


# ---------------------------------------------------------------------- #
# ADWINDetector (simplified)                                              #
# ---------------------------------------------------------------------- #


class ADWINDetector:
    """
    Simplified ADaptive WINdowing drift detector (Bifet & Gavaldà 2007).

    Maintains a window of recent observations and flags drift when the
    mean of an older sub-window and a newer sub-window differ by more
    than a confidence-bound-based threshold.

    This is NOT a line-for-line implementation of the original algorithm
    (which recursively bisects); it is a lightweight batch variant using
    Hoeffding's inequality at the window midpoint, sufficient for
    Shiremoot Finance Slice 10 regime-split detection.

    Args:
        delta:                Confidence parameter (lower = stricter).
        min_window:           Minimum total window size before testing.
        minor_delta_factor:   Scales the Hoeffding bound for MINOR severity.
    """

    def __init__(
        self,
        delta: float = ADWIN_DEFAULT_DELTA,
        min_window: int = 32,
        minor_delta_factor: float = 0.5,
    ) -> None:
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if min_window < 8:
            raise ValueError(
                f"min_window must be at least 8, got {min_window}"
            )
        if not 0.0 < minor_delta_factor < 1.0:
            raise ValueError(
                f"minor_delta_factor must be in (0, 1), got "
                f"{minor_delta_factor}"
            )
        self.delta = delta
        self.min_window = min_window
        self.minor_delta_factor = minor_delta_factor

    def detect(
        self,
        stream: np.ndarray,
    ) -> DriftReport:
        """
        Run the ADWIN-style bisection test on a stream.

        The stream is split at its midpoint; mean difference is compared
        to the Hoeffding-derived bound for a MAJOR flag, and a looser
        bound (minor_delta_factor × tight bound) for a MINOR flag.
        """
        x = np.asarray(stream, dtype=np.float64).ravel()
        if len(x) < self.min_window:
            raise ValueError(
                f"Stream too short: {len(x)} < min_window={self.min_window}"
            )

        mid = len(x) // 2
        older = x[:mid]
        newer = x[mid:]
        delta_mean = float(abs(newer.mean() - older.mean()))

        # Hoeffding-style bound combining both sub-windows
        n_eff = 1.0 / (1.0 / len(older) + 1.0 / len(newer))
        # Bound on |E[newer] - E[older]| at confidence (1 - delta):
        # sqrt((1 / (2 * n_eff)) * ln(2 / delta))
        major_bound = float(
            np.sqrt((1.0 / (2.0 * n_eff)) * np.log(2.0 / self.delta))
        )
        minor_bound = self.minor_delta_factor * major_bound

        if delta_mean > major_bound:
            severity = DriftSeverity.MAJOR
        elif delta_mean > minor_bound:
            severity = DriftSeverity.MINOR
        else:
            severity = DriftSeverity.NONE

        return DriftReport(
            detector_name="ADWINDetector",
            metric_name="window_delta",
            metric_value=delta_mean,
            severity=severity,
            is_drifting=severity is not DriftSeverity.NONE,
            reference_n=len(older),
            current_n=len(newer),
            timestamp=datetime.now(timezone.utc),
            extra_context={
                "delta": self.delta,
                "major_bound": major_bound,
                "minor_bound": minor_bound,
                "older_mean": float(older.mean()),
                "newer_mean": float(newer.mean()),
            },
        )


__all__ = [
    "DriftSeverity",
    "DriftReport",
    "PSIDetector",
    "KSDriftDetector",
    "ADWINDetector",
    "PSI_MINOR_THRESHOLD",
    "PSI_MAJOR_THRESHOLD",
    "KS_MINOR_P_THRESHOLD",
    "KS_MAJOR_P_THRESHOLD",
    "ADWIN_DEFAULT_DELTA",
]
