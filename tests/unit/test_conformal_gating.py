"""
Unit tests for `shiremoot_finance.conformal_gating` — Commit 4.

Coverage targets (per roadmap v2.2 §5 Commit 4, ≥93% statement coverage):
  - Tier-aware theta dispatch                     (8 tests)
  - ConformalDecision evaluation + rules          (6 tests)
  - Finding 1: ThetaOverrideEntry audit trail     (6 tests)
  - Finding 2: parsimony flag                     (4 tests)
  - Input validation + error paths                (6 tests)
  - Integration with ShieldedQMDPController contract (3 tests)
Total: 33 tests.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pytest

from shiremoot_finance.conformal_gating import (
    DEFAULT_PARSIMONY_WIDTH_BY_TIER,
    DEFAULT_THETA_BY_TIER,
    RegulatoryConformalGate,
    RiskTier,
    ThetaOverrideEntry,
)

# ----------------------------------------------------------------- #
# Test fixtures — stub ConformalScoringWrapper                      #
# ----------------------------------------------------------------- #


class _StubWrapper:
    """Deterministic stub mimicking pinkmate.ConformalScoringWrapper."""

    def __init__(self, point: float, lower: float, upper: float) -> None:
        self.point = point
        self.lower = lower
        self.upper = upper
        self.calls: list[tuple[Any, float]] = []

    def predict_with_interval(
        self, X: np.ndarray, confidence_level: float = 0.90
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        self.calls.append((X.copy(), confidence_level))
        return (
            np.array([self.point]),
            (np.array([self.lower]), np.array([self.upper])),
        )


class _BadIntervalWrapper:
    def predict_with_interval(
        self, X: np.ndarray, confidence_level: float = 0.90
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        return (np.array([0.5]), (np.array([0.8]), np.array([0.2])))


@pytest.fixture
def sample_X() -> np.ndarray:
    return np.array([0.1, 0.2, 0.3, 0.4])


# ================================================================= #
# Group 1 — Tier-aware theta dispatch (8 tests)                     #
# ================================================================= #


class TestTierAwareTheta:
    def test_default_theta_for_critical_is_strictest(self) -> None:
        assert DEFAULT_THETA_BY_TIER[RiskTier.CRITICAL] == 0.85

    def test_default_theta_for_material(self) -> None:
        assert DEFAULT_THETA_BY_TIER[RiskTier.MATERIAL] == 0.75

    def test_default_theta_for_moderate(self) -> None:
        assert DEFAULT_THETA_BY_TIER[RiskTier.MODERATE] == 0.65

    def test_default_theta_for_immaterial_is_loosest(self) -> None:
        assert DEFAULT_THETA_BY_TIER[RiskTier.IMMATERIAL] == 0.50

    def test_theta_is_monotonic_across_tiers(self) -> None:
        thetas = [
            DEFAULT_THETA_BY_TIER[RiskTier.CRITICAL],
            DEFAULT_THETA_BY_TIER[RiskTier.MATERIAL],
            DEFAULT_THETA_BY_TIER[RiskTier.MODERATE],
            DEFAULT_THETA_BY_TIER[RiskTier.IMMATERIAL],
        ]
        assert thetas == sorted(thetas, reverse=True)

    def test_current_theta_reflects_defaults(self, sample_X: np.ndarray) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.86, 0.94))
        for tier, theta in DEFAULT_THETA_BY_TIER.items():
            assert gate.current_theta(tier) == theta

    def test_evaluate_uses_tier_specific_theta(
        self, sample_X: np.ndarray
    ) -> None:
        # Same point 0.80: commits for IMMATERIAL (θ=0.50), fails for CRITICAL (θ=0.85)
        gate = RegulatoryConformalGate(_StubWrapper(0.80, 0.78, 0.82))
        d_imm = gate.evaluate(sample_X, RiskTier.IMMATERIAL)
        d_crit = gate.evaluate(sample_X, RiskTier.CRITICAL)
        assert d_imm.commits_under_point_rule is True
        assert d_crit.commits_under_point_rule is False

    def test_evaluate_honours_custom_theta_map(
        self, sample_X: np.ndarray
    ) -> None:
        custom = {
            RiskTier.CRITICAL: 0.95,
            RiskTier.MATERIAL: 0.85,
            RiskTier.MODERATE: 0.70,
            RiskTier.IMMATERIAL: 0.55,
        }
        gate = RegulatoryConformalGate(
            _StubWrapper(0.92, 0.90, 0.94), theta_by_tier=custom
        )
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        assert d.theta == 0.95
        assert d.commits_under_point_rule is False


# ================================================================= #
# Group 2 — ConformalDecision evaluation + rules (6 tests)          #
# ================================================================= #


class TestConformalDecision:
    def test_commits_under_point_rule_when_point_meets_theta(
        self, sample_X: np.ndarray
    ) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.85, 0.80, 0.90))
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        assert d.commits_under_point_rule is True

    def test_conservative_rule_stricter_than_point_rule(
        self, sample_X: np.ndarray
    ) -> None:
        # point meets theta but lower bound does NOT (SS1/23 P3 bite)
        gate = RegulatoryConformalGate(_StubWrapper(0.86, 0.80, 0.92))
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        assert d.commits_under_point_rule is True
        assert d.commits_under_conservative_rule is False

    def test_conservative_rule_passes_when_lower_bound_meets_theta(
        self, sample_X: np.ndarray
    ) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.90, 0.86, 0.94))
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        assert d.commits_under_point_rule is True
        assert d.commits_under_conservative_rule is True

    def test_interval_width_property(self, sample_X: np.ndarray) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.70, 0.55, 0.85))
        d = gate.evaluate(sample_X, RiskTier.MATERIAL)
        assert d.interval_width == pytest.approx(0.30)

    def test_conformal_asymmetry_positive_when_point_in_upper_half(
        self, sample_X: np.ndarray
    ) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.80, 0.60, 0.90))
        d = gate.evaluate(sample_X, RiskTier.MATERIAL)
        # midpoint = 0.75, point = 0.80 → asymmetry = +0.05
        assert d.conformal_asymmetry == pytest.approx(0.05)

    def test_decision_is_frozen(self, sample_X: np.ndarray) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        with pytest.raises(FrozenInstanceError):
            d.theta = 0.5  # type: ignore[misc]


# ================================================================= #
# Group 3 — Finding 1: ThetaOverrideEntry audit trail (6 tests)     #
# ================================================================= #


class TestFinding1AuditTrail:
    def test_set_theta_returns_override_entry(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        entry = gate.set_theta(
            RiskTier.CRITICAL,
            0.90,
            smf_audit_note="PRA SS1/23 P3 strengthened bank post-Q3 review",
            smf_holder_id="SMF-12345-KS",
        )
        assert isinstance(entry, ThetaOverrideEntry)
        assert entry.old_theta == 0.85
        assert entry.new_theta == 0.90
        assert entry.risk_tier is RiskTier.CRITICAL

    def test_override_history_is_append_only_tuple(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        gate.set_theta(
            RiskTier.CRITICAL, 0.88,
            smf_audit_note="first change", smf_holder_id="SMF-1",
        )
        gate.set_theta(
            RiskTier.CRITICAL, 0.90,
            smf_audit_note="second change", smf_holder_id="SMF-1",
        )
        history = gate.theta_override_history
        assert isinstance(history, tuple)
        assert len(history) == 2
        assert history[0].new_theta == 0.88
        assert history[1].old_theta == 0.88
        assert history[1].new_theta == 0.90

    def test_override_entry_digest_is_deterministic(self) -> None:
        ts = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
        e1 = ThetaOverrideEntry(
            timestamp=ts, risk_tier=RiskTier.MATERIAL,
            old_theta=0.75, new_theta=0.80,
            smf_audit_note="x", smf_holder_id="SMF-9",
        )
        e2 = ThetaOverrideEntry(
            timestamp=ts, risk_tier=RiskTier.MATERIAL,
            old_theta=0.75, new_theta=0.80,
            smf_audit_note="x", smf_holder_id="SMF-9",
        )
        assert e1.digest() == e2.digest()
        assert len(e1.digest()) == 64  # SHA-256 hex

    def test_override_entry_digest_changes_with_note(self) -> None:
        ts = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
        e1 = ThetaOverrideEntry(
            timestamp=ts, risk_tier=RiskTier.MATERIAL,
            old_theta=0.75, new_theta=0.80,
            smf_audit_note="original", smf_holder_id="SMF-9",
        )
        e2 = ThetaOverrideEntry(
            timestamp=ts, risk_tier=RiskTier.MATERIAL,
            old_theta=0.75, new_theta=0.80,
            smf_audit_note="tampered", smf_holder_id="SMF-9",
        )
        assert e1.digest() != e2.digest()

    def test_override_entry_is_frozen(self) -> None:
        entry = ThetaOverrideEntry(
            timestamp=datetime.now(timezone.utc),
            risk_tier=RiskTier.CRITICAL,
            old_theta=0.85, new_theta=0.90,
            smf_audit_note="n", smf_holder_id="h",
        )
        with pytest.raises(FrozenInstanceError):
            entry.new_theta = 0.99  # type: ignore[misc]

    def test_override_entry_digest_includes_extra_context(self) -> None:
        ts = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
        e1 = ThetaOverrideEntry(
            timestamp=ts, risk_tier=RiskTier.MATERIAL,
            old_theta=0.75, new_theta=0.80,
            smf_audit_note="n", smf_holder_id="h",
            extra_context={"ticket": "JIRA-1"},
        )
        e2 = ThetaOverrideEntry(
            timestamp=ts, risk_tier=RiskTier.MATERIAL,
            old_theta=0.75, new_theta=0.80,
            smf_audit_note="n", smf_holder_id="h",
            extra_context={"ticket": "JIRA-2"},
        )
        assert e1.digest() != e2.digest()


# ================================================================= #
# Group 4 — Finding 2: parsimony flag (4 tests)                     #
# ================================================================= #


class TestFinding2Parsimony:
    def test_narrow_interval_does_not_flag_parsimony(
        self, sample_X: np.ndarray
    ) -> None:
        # CRITICAL threshold is 0.15; width 0.08 is well under
        gate = RegulatoryConformalGate(_StubWrapper(0.90, 0.86, 0.94))
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        assert d.parsimony_flag is False

    def test_wide_interval_flags_parsimony(
        self, sample_X: np.ndarray
    ) -> None:
        # CRITICAL threshold 0.15; width 0.30 exceeds
        gate = RegulatoryConformalGate(_StubWrapper(0.90, 0.75, 1.05))
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        assert d.parsimony_flag is True

    def test_parsimony_threshold_relaxes_for_immaterial(
        self, sample_X: np.ndarray
    ) -> None:
        # IMMATERIAL threshold 0.50; width 0.30 does NOT flag
        gate = RegulatoryConformalGate(_StubWrapper(0.90, 0.75, 1.05))
        d = gate.evaluate(sample_X, RiskTier.IMMATERIAL)
        assert d.parsimony_flag is False

    def test_current_parsimony_threshold_matches_defaults(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        for tier, width in DEFAULT_PARSIMONY_WIDTH_BY_TIER.items():
            assert gate.current_parsimony_threshold(tier) == width


# ================================================================= #
# Group 5 — Input validation + error paths (6 tests)                #
# ================================================================= #


class TestValidation:
    def test_set_theta_rejects_empty_audit_note(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        with pytest.raises(ValueError, match="smf_audit_note"):
            gate.set_theta(
                RiskTier.CRITICAL, 0.90,
                smf_audit_note="   ", smf_holder_id="SMF-1",
            )

    def test_set_theta_rejects_empty_holder_id(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        with pytest.raises(ValueError, match="smf_holder_id"):
            gate.set_theta(
                RiskTier.CRITICAL, 0.90,
                smf_audit_note="legitimate", smf_holder_id="",
            )

    def test_set_theta_rejects_out_of_range_theta(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            gate.set_theta(
                RiskTier.CRITICAL, 1.5,
                smf_audit_note="n", smf_holder_id="h",
            )

    def test_set_theta_rejects_non_risktier_key(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        with pytest.raises(ValueError, match="RiskTier"):
            gate.set_theta(
                "critical",  # type: ignore[arg-type]
                0.9, smf_audit_note="n", smf_holder_id="h",
            )

    def test_constructor_rejects_bad_confidence_level(self) -> None:
        with pytest.raises(ValueError, match="confidence_level"):
            RegulatoryConformalGate(
                _StubWrapper(0.9, 0.85, 0.95), confidence_level=1.5
            )

    def test_evaluate_raises_on_invalid_interval(
        self, sample_X: np.ndarray
    ) -> None:
        gate = RegulatoryConformalGate(_BadIntervalWrapper())
        with pytest.raises(ValueError, match="invalid interval"):
            gate.evaluate(sample_X, RiskTier.MATERIAL)


# ================================================================= #
# Group 6 — Integration with ShieldedQMDPController contract (3)    #
# ================================================================= #


class TestShieldedQMDPIntegration:
    """
    The gate supplies (point_score, lower_bound, theta) to
    `ShieldedQMDPController.commit(conformal_point=..., conformal_lower=...,
    theta=...)`. These tests lock the attribute names and types that
    Commit 2 (SHA 95cb010) already depends on.
    """

    def test_decision_exposes_commit_triple(
        self, sample_X: np.ndarray
    ) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.90, 0.86, 0.94))
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        # Contract: these three attributes feed controller.commit()
        assert isinstance(d.point_score, float)
        assert isinstance(d.lower_bound, float)
        assert isinstance(d.theta, float)

    def test_conservative_rule_implies_point_rule(
        self, sample_X: np.ndarray
    ) -> None:
        # If lower >= theta then point >= lower >= theta always
        gate = RegulatoryConformalGate(_StubWrapper(0.90, 0.86, 0.94))
        d = gate.evaluate(sample_X, RiskTier.CRITICAL)
        if d.commits_under_conservative_rule:
            assert d.commits_under_point_rule

    def test_confidence_level_passed_through_to_wrapper(
        self, sample_X: np.ndarray
    ) -> None:
        stub = _StubWrapper(0.9, 0.85, 0.95)
        gate = RegulatoryConformalGate(stub, confidence_level=0.95)
        gate.evaluate(sample_X, RiskTier.MATERIAL)
        assert stub.calls[-1][1] == 0.95


# ================================================================= #
# Group 7 — Extra coverage: edge-case guards                        #
# ================================================================= #


class TestEdgeGuards:
    def test_constructor_rejects_non_risktier_theta_key(self) -> None:
        with pytest.raises(ValueError, match="RiskTier"):
            RegulatoryConformalGate(
                _StubWrapper(0.9, 0.85, 0.95),
                theta_by_tier={"CRITICAL": 0.85},  # type: ignore[dict-item]
            )

    def test_constructor_rejects_out_of_range_parsimony_width(self) -> None:
        with pytest.raises(ValueError, match="parsimony width"):
            RegulatoryConformalGate(
                _StubWrapper(0.9, 0.85, 0.95),
                parsimony_width_by_tier={RiskTier.CRITICAL: 1.5},
            )

    def test_evaluate_rejects_non_risktier(
        self, sample_X: np.ndarray
    ) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        with pytest.raises(ValueError, match="RiskTier"):
            gate.evaluate(sample_X, "critical")  # type: ignore[arg-type]

    def test_current_theta_rejects_non_risktier(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        with pytest.raises(ValueError, match="RiskTier"):
            gate.current_theta("critical")  # type: ignore[arg-type]

    def test_current_parsimony_threshold_rejects_non_risktier(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        with pytest.raises(ValueError, match="RiskTier"):
            gate.current_parsimony_threshold("x")  # type: ignore[arg-type]

    def test_set_theta_rejects_non_numeric_theta(self) -> None:
        gate = RegulatoryConformalGate(_StubWrapper(0.9, 0.85, 0.95))
        with pytest.raises(ValueError, match="numeric"):
            gate.set_theta(
                RiskTier.CRITICAL,
                "high",  # type: ignore[arg-type]
                smf_audit_note="n", smf_holder_id="h",
            )
