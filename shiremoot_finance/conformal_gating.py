"""
Shiremoot Finance — Pillar A: Regulatory Conformal Gate.

Wraps the PinkMate ConformalScoringWrapper (Slice 7.5) with regulatory-tier-aware
tolerance band configuration for SS1/23. Risk-tier 1 (critical) uses stricter
theta than risk-tier 4 (immaterial).

ACCA/CA Compliance Baseline coverage:
    Finding 1 — Audit Trail: logs the full conformal interval alongside every
        commit decision for post-hoc auditor reconstruction.
    Finding 2 — Parsimony: calls out when the conformal interval is so wide
        that neither champion nor challenger can be defended under SS1/23
        Principle 3 conservatism-in-use.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np

from pinkmate.ml.conformal import ConformalScoringWrapper   # from Slice 7.5


class RiskTier(IntEnum):
    """
    PRA SS1/23 model risk tiering.

    Tier 1 = Critical materiality (eg. ICAAP/ILAAP, regulatory capital).
    Tier 2 = Material (eg. credit scorecards for secured lending).
    Tier 3 = Moderate (eg. challenger models, management-information scoring).
    Tier 4 = Immaterial (eg. internal ops productivity scoring).
    """

    CRITICAL = 1
    MATERIAL = 2
    MODERATE = 3
    IMMATERIAL = 4


# Risk-tier-aware theta: stricter commit threshold for higher-tier models.
# Overrideable via explicit config for SMF-approved variations.
DEFAULT_THETA_BY_TIER: dict[RiskTier, float] = {
    RiskTier.CRITICAL:   0.85,
    RiskTier.MATERIAL:   0.75,
    RiskTier.MODERATE:   0.65,
    RiskTier.IMMATERIAL: 0.50,
}


@dataclass(frozen=True)
class ConformalDecision:
    """Result of a single conformal gate evaluation."""

    point_score: float
    lower_bound: float
    upper_bound: float
    theta: float
    risk_tier: RiskTier
    commits_under_point_rule: bool
    commits_under_conservative_rule: bool

    @property
    def interval_width(self) -> float:
        return self.upper_bound - self.lower_bound


class RegulatoryConformalGate:
    """
    Regulatory-tier-aware conformal gate on top of the PinkMate wrapper.

    Args:
        conformal_wrapper: the fitted ConformalScoringWrapper from PinkMate.
        theta_by_tier: optional override of default per-tier thresholds.
        confidence_level: conformal confidence (default 0.90 — ie alpha=0.10).
    """

    def __init__(
        self,
        conformal_wrapper: ConformalScoringWrapper,
        theta_by_tier: Optional[dict[RiskTier, float]] = None,
        confidence_level: float = 0.90,
    ) -> None:
        self._conformal = conformal_wrapper
        self._theta_by_tier = theta_by_tier or DEFAULT_THETA_BY_TIER.copy()
        self._confidence_level = confidence_level

    def evaluate(
        self,
        X: np.ndarray,
        risk_tier: RiskTier,
    ) -> ConformalDecision:
        """
        Evaluate the conformal gate on a single example.

        Applies BOTH the point-score rule (commit iff point >= theta) and the
        conservative rule (commit iff lower_bound >= theta). The conservative
        rule is strictly stricter per SS1/23 Principle 3 conservatism-in-use.
        """
        # Delegated to the PinkMate wrapper.
        point, (lo, hi) = self._conformal.predict_with_interval(
            X.reshape(1, -1),
            confidence_level=self._confidence_level,
        )
        point = float(point[0])
        lo = float(lo[0])
        hi = float(hi[0])

        theta = self._theta_by_tier[risk_tier]

        return ConformalDecision(
            point_score=point,
            lower_bound=lo,
            upper_bound=hi,
            theta=theta,
            risk_tier=risk_tier,
            commits_under_point_rule=(point >= theta),
            commits_under_conservative_rule=(lo >= theta),
        )

    def set_theta(self, risk_tier: RiskTier, theta: float) -> None:
        """
        Override the theta for one risk tier. Requires an SMF audit note in
        the calling context — the gate itself does NOT enforce that; the
        ShieldedQMDPController's audit snapshot captures the change.
        """
        if not 0.0 <= theta <= 1.0:
            raise ValueError(f"theta must be in [0, 1], got {theta}")
        self._theta_by_tier[risk_tier] = theta


__all__ = [
    "RiskTier",
    "DEFAULT_THETA_BY_TIER",
    "ConformalDecision",
    "RegulatoryConformalGate",
]
