"""
Shiremoot Finance — Pillar A: Regulatory Conformal Gate (Commit 4).

Wraps the PinkMate ConformalScoringWrapper (Slice 7.5) with
regulatory-tier-aware tolerance band configuration for PRA SS1/23.
Risk-tier 1 (critical) uses stricter theta than risk-tier 4 (immaterial).

This module supplies the `(point_score, lower_bound, theta)` triple that
activates Layers 1 and 2 of the `ShieldedQMDPController._gate()`
(Commit 2, SHA 95cb010). Without conformal inputs the shield operates
in reduced 2-layer mode (entropy + tail_risk only); with them the full
four-layer gate becomes active.

ACCA/CA Compliance Baseline coverage:
    Finding 1 — Audit Trail: `.set_theta()` requires an SMF audit note
        and persists an immutable `ThetaOverrideEntry` with SHA-256
        tamper-evidence. Override history is append-only.
    Finding 2 — Parsimony (SS1/23 Principle 3 conservatism-in-use):
        `ConformalDecision.parsimony_flag` fires when the conformal
        interval is wider than `parsimony_width_threshold`, signalling
        that neither champion nor challenger can be defended on the
        given input.

References:
    - Roadmap: docs/shiremoot_finance_slice_8_commit_roadmap.md v2.2 §5 Commit 4
    - PRA SS1/23 Principle 3 (conservatism in use)
    - MAPIE (Taquet et al. 2022) — conformal prediction library
    - Slice 7.5 ConformalScoringWrapper (pinkmate submodule)
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any

import numpy as np

try:
    from pinkmate.ml.conformal import ConformalScoringWrapper
    _HAS_PINKMATE = True
except ImportError:
    _HAS_PINKMATE = False

    class ConformalScoringWrapper:  # type: ignore[no-redef]
        """Fallback stub when pinkmate submodule is unavailable."""

        def predict_with_interval(
            self, X: np.ndarray, confidence_level: float = 0.90
        ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
            raise ImportError(
                "pinkmate.ml.conformal.ConformalScoringWrapper not installed. "
                "Supply a drop-in wrapper via dependency injection for tests."
            )


# ---------------------------------------------------------------------- #
# Enums + constants                                                       #
# ---------------------------------------------------------------------- #


class RiskTier(IntEnum):
    """
    PRA SS1/23 model risk tiering.

    Tier 1 — Critical: ICAAP/ILAAP, regulatory capital, credit limits
    Tier 2 — Material: credit scorecards for secured lending
    Tier 3 — Moderate: challenger models, management-information scoring
    Tier 4 — Immaterial: internal ops productivity scoring
    """

    CRITICAL = 1
    MATERIAL = 2
    MODERATE = 3
    IMMATERIAL = 4


# Risk-tier-aware theta: stricter commit threshold for higher-tier models.
# Overrideable only via `.set_theta()` with SMF audit note (Finding 1).
DEFAULT_THETA_BY_TIER: dict[RiskTier, float] = {
    RiskTier.CRITICAL:   0.85,
    RiskTier.MATERIAL:   0.75,
    RiskTier.MODERATE:   0.65,
    RiskTier.IMMATERIAL: 0.50,
}


# Finding 2 parsimony: if conformal interval wider than this, neither champion
# nor challenger can be defended under SS1/23 Principle 3. Tier-aware defaults.
DEFAULT_PARSIMONY_WIDTH_BY_TIER: dict[RiskTier, float] = {
    RiskTier.CRITICAL:   0.15,
    RiskTier.MATERIAL:   0.25,
    RiskTier.MODERATE:   0.35,
    RiskTier.IMMATERIAL: 0.50,
}


# ---------------------------------------------------------------------- #
# ConformalDecision dataclass                                             #
# ---------------------------------------------------------------------- #


@dataclass(frozen=True)
class ConformalDecision:
    """
    Result of a single conformal gate evaluation.

    Supplies (point_score, lower_bound, theta) to
    `ShieldedQMDPController.commit()` for Layers 1+2 activation.

    Attributes:
        point_score:    Conformal point prediction.
        lower_bound:    Lower conformal interval bound (SS1/23 P3 conservatism).
        upper_bound:    Upper conformal interval bound.
        theta:          Tier-aware decision threshold.
        risk_tier:      The PRA SS1/23 risk tier assigned to this model.
        confidence_level: 1 - alpha (default 0.90 = 90% coverage).
        commits_under_point_rule:        True iff point_score >= theta.
        commits_under_conservative_rule: True iff lower_bound >= theta
                                         (strictly stricter per SS1/23 P3).
        parsimony_flag:  True iff interval_width > parsimony_threshold
                         (Finding 2: too wide to defend either model).
    """

    point_score: float
    lower_bound: float
    upper_bound: float
    theta: float
    risk_tier: RiskTier
    confidence_level: float
    commits_under_point_rule: bool
    commits_under_conservative_rule: bool
    parsimony_flag: bool

    @property
    def interval_width(self) -> float:
        """Upper - lower conformal interval width."""
        return self.upper_bound - self.lower_bound

    @property
    def conformal_asymmetry(self) -> float:
        """
        Signed distance from point to the midpoint of the interval.

        Positive value → point is in the upper half of the interval.
        Used by downstream calibration diagnostics.
        """
        midpoint = 0.5 * (self.upper_bound + self.lower_bound)
        return self.point_score - midpoint


# ---------------------------------------------------------------------- #
# ThetaOverrideEntry — Finding 1 audit record                             #
# ---------------------------------------------------------------------- #


@dataclass(frozen=True)
class ThetaOverrideEntry:
    """
    Immutable audit entry for a `.set_theta()` override (Finding 1).

    Every override of the default theta for a risk tier requires:
      - a non-empty SMF audit note justifying the change
      - a named SMF holder identifier (SM&CR accountability)
      - a timestamp

    The `digest()` method produces a SHA-256 of a canonical serialisation
    for tamper-evidence. Override history is append-only via the owning
    `RegulatoryConformalGate.theta_override_history` property.
    """

    timestamp: datetime
    risk_tier: RiskTier
    old_theta: float
    new_theta: float
    smf_audit_note: str
    smf_holder_id: str
    extra_context: Mapping[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        """SHA-256 digest of canonical serialisation for tamper-evidence."""
        extras = sorted(
            (str(k), str(v)) for k, v in self.extra_context.items()
        )
        serialised = (
            f"{self.timestamp.isoformat()}|"
            f"{self.risk_tier.value}|"
            f"{self.old_theta:.12f}|"
            f"{self.new_theta:.12f}|"
            f"{self.smf_audit_note}|"
            f"{self.smf_holder_id}|"
            f"{extras}"
        )
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------- #
# RegulatoryConformalGate — the main class                                #
# ---------------------------------------------------------------------- #


class RegulatoryConformalGate:
    """
    Regulatory-tier-aware conformal gate on top of the PinkMate wrapper.

    The gate produces `(point_score, lower_bound, theta)` triples that
    activate Layers 1+2 of `ShieldedQMDPController._gate()` (Commit 2).
    Without this wiring, the shield operates in reduced 2-layer mode
    (entropy + tail_risk only).

    Interface contract (consumed by `ShieldedQMDPController.commit()`):
        decision = gate.evaluate(X, risk_tier=RiskTier.MATERIAL)
        shielded_decision = controller.commit(
            observation=X,
            conformal_point=decision.point_score,
            conformal_lower=decision.lower_bound,
            theta=decision.theta,
        )

    Args:
        conformal_wrapper: a fitted ConformalScoringWrapper from the
            pinkmate submodule. For testing, any object exposing a
            `predict_with_interval(X, confidence_level)` method works.
        theta_by_tier: optional override of default per-tier thresholds.
            Keys must be valid `RiskTier` members.
        confidence_level: conformal confidence (default 0.90 = alpha 0.10).
            Must be in (0, 1).
        parsimony_width_by_tier: optional override of Finding 2 width
            thresholds. Keys must be valid `RiskTier` members.
    """

    def __init__(
        self,
        conformal_wrapper: Any,
        theta_by_tier: dict[RiskTier, float] | None = None,
        confidence_level: float = 0.90,
        parsimony_width_by_tier: dict[RiskTier, float] | None = None,
    ) -> None:
        if not 0.0 < confidence_level < 1.0:
            raise ValueError(
                f"confidence_level must be in (0, 1), got {confidence_level!r}"
            )

        self._conformal = conformal_wrapper
        self._theta_by_tier: dict[RiskTier, float] = (
            theta_by_tier if theta_by_tier is not None
            else DEFAULT_THETA_BY_TIER.copy()
        )
        self._confidence_level = confidence_level
        self._parsimony_width_by_tier: dict[RiskTier, float] = (
            parsimony_width_by_tier if parsimony_width_by_tier is not None
            else DEFAULT_PARSIMONY_WIDTH_BY_TIER.copy()
        )
        # Validate incoming override maps
        for tier, theta in self._theta_by_tier.items():
            self._validate_theta(theta)
            if not isinstance(tier, RiskTier):
                raise ValueError(
                    f"theta_by_tier keys must be RiskTier members, got {tier!r}"
                )
        for tier, width in self._parsimony_width_by_tier.items():
            if not 0.0 <= width <= 1.0:
                raise ValueError(
                    f"parsimony width must be in [0, 1], got {width!r}"
                )

        # Finding 1 append-only override history
        self._override_history: list[ThetaOverrideEntry] = []

    # ---- Core API ----

    def evaluate(
        self,
        X: np.ndarray,
        risk_tier: RiskTier,
    ) -> ConformalDecision:
        """
        Evaluate the conformal gate on a single example.

        Applies BOTH the point-score rule (commit iff point >= theta) and
        the conservative rule (commit iff lower_bound >= theta). The
        conservative rule is strictly stricter per SS1/23 Principle 3
        conservatism-in-use.

        Also computes the Finding 2 parsimony flag.
        """
        if not isinstance(risk_tier, RiskTier):
            raise ValueError(
                f"risk_tier must be a RiskTier member, got {risk_tier!r}"
            )

        X_arr = np.asarray(X, dtype=np.float64).reshape(1, -1)
        point, (lo, hi) = self._conformal.predict_with_interval(
            X_arr, confidence_level=self._confidence_level
        )
        point_f = float(point[0])
        lo_f = float(lo[0])
        hi_f = float(hi[0])

        if hi_f < lo_f:
            raise ValueError(
                f"Conformal wrapper returned invalid interval "
                f"(upper={hi_f} < lower={lo_f})"
            )

        theta = self._theta_by_tier[risk_tier]
        width = hi_f - lo_f
        parsimony_threshold = self._parsimony_width_by_tier[risk_tier]
        parsimony_flag = width > parsimony_threshold

        return ConformalDecision(
            point_score=point_f,
            lower_bound=lo_f,
            upper_bound=hi_f,
            theta=theta,
            risk_tier=risk_tier,
            confidence_level=self._confidence_level,
            commits_under_point_rule=(point_f >= theta),
            commits_under_conservative_rule=(lo_f >= theta),
            parsimony_flag=parsimony_flag,
        )

    def set_theta(
        self,
        risk_tier: RiskTier,
        theta: float,
        *,
        smf_audit_note: str,
        smf_holder_id: str,
        extra_context: Mapping[str, Any] | None = None,
    ) -> ThetaOverrideEntry:
        """
        Override the theta for one risk tier (Finding 1 compliant).

        Requires:
          - `smf_audit_note`: non-empty justification (SM&CR + SS1/23 P3)
          - `smf_holder_id`: named SMF holder (SM&CR accountability)

        Returns the immutable `ThetaOverrideEntry` appended to the
        gate's override history. Override history is append-only; it
        can be retrieved via `.theta_override_history` but never mutated.
        """
        if not isinstance(risk_tier, RiskTier):
            raise ValueError(
                f"risk_tier must be a RiskTier member, got {risk_tier!r}"
            )
        self._validate_theta(theta)
        if not isinstance(smf_audit_note, str) or not smf_audit_note.strip():
            raise ValueError("smf_audit_note must be a non-empty string")
        if not isinstance(smf_holder_id, str) or not smf_holder_id.strip():
            raise ValueError("smf_holder_id must be a non-empty string")

        old_theta = float(self._theta_by_tier[risk_tier])
        new_theta = float(theta)
        self._theta_by_tier[risk_tier] = new_theta

        entry = ThetaOverrideEntry(
            timestamp=datetime.now(timezone.utc),
            risk_tier=risk_tier,
            old_theta=old_theta,
            new_theta=new_theta,
            smf_audit_note=smf_audit_note,
            smf_holder_id=smf_holder_id,
            extra_context=dict(extra_context or {}),
        )
        self._override_history.append(entry)
        return entry

    # ---- Read-only properties ----

    @property
    def confidence_level(self) -> float:
        return self._confidence_level

    @property
    def theta_override_history(self) -> tuple[ThetaOverrideEntry, ...]:
        """Append-only view of all theta overrides (Finding 1 audit)."""
        return tuple(self._override_history)

    def current_theta(self, risk_tier: RiskTier) -> float:
        """Current theta for a risk tier, reflecting any overrides applied."""
        if not isinstance(risk_tier, RiskTier):
            raise ValueError(
                f"risk_tier must be a RiskTier member, got {risk_tier!r}"
            )
        return self._theta_by_tier[risk_tier]

    def current_parsimony_threshold(self, risk_tier: RiskTier) -> float:
        """Current parsimony-width threshold for a risk tier."""
        if not isinstance(risk_tier, RiskTier):
            raise ValueError(
                f"risk_tier must be a RiskTier member, got {risk_tier!r}"
            )
        return self._parsimony_width_by_tier[risk_tier]

    # ---- Internal helpers ----

    @staticmethod
    def _validate_theta(theta: float) -> None:
        if not isinstance(theta, (int, float)):
            raise ValueError(f"theta must be numeric, got {type(theta)!r}")
        if not 0.0 <= theta <= 1.0:
            raise ValueError(f"theta must be in [0, 1], got {theta}")


__all__ = [
    "DEFAULT_PARSIMONY_WIDTH_BY_TIER",
    "DEFAULT_THETA_BY_TIER",
    "ConformalDecision",
    "RegulatoryConformalGate",
    "RiskTier",
    "ThetaOverrideEntry",
]
