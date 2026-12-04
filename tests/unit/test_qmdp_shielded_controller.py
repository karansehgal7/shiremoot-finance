"""
Unit tests for `ShieldedQMDPController` orchestration + `ActiveSensingDetector`.

Uses lightweight mocks for the belief estimator and tail-risk model so
Commit 2 can be tested in isolation, without requiring Commits 3 or 6.
Full integration tests (with real modules + pinkmate submodule) land in
Commit 9 (`tests/integration/`).

Target: lift coverage of qmdp_shielded.py >= 92% per roadmap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from shiremoot_finance.qmdp_shielded import (
    ActiveSensingDetector,
    OverrideReason,
    ShieldAction,
    ShieldedQMDPController,
)

# --------------------------------------------------------------------- #
# Lightweight test doubles (NO pinkmate dependency required)             #
# --------------------------------------------------------------------- #


@dataclass
class _MockBelief:
    """Stand-in for pinkmate.qmdp_formal.SuperposedBelief."""

    distribution: np.ndarray


class _MockBeliefEstimator:
    """Returns a fixed belief + weights_sha."""

    def __init__(self, distribution: np.ndarray, weights_sha: str = "mock_sha_42"):
        self._distribution = distribution
        self._weights_sha = weights_sha

    def belief(self, observation):  # noqa: ARG002
        return _MockBelief(distribution=np.asarray(self._distribution, dtype=np.float64))

    def weights_sha(self) -> str:
        return self._weights_sha


class _MockTailRiskModel:
    """Returns a fixed scalar tail risk from `.compute(belief, index)`."""

    def __init__(self, tail_risk_value: float):
        self._value = tail_risk_value

    def compute(self, belief, chosen_action_index):  # noqa: ARG002
        return self._value


def _mock_action_values(belief):  # noqa: ARG001
    """4-action stub where action index 2 is the argmax."""
    return np.array([1.0, 2.0, 5.0, 3.0], dtype=np.float64)


def _make_controller(
    distribution: np.ndarray,
    tail_risk: float,
    tau_entropy: float = 1.0,
    tau_risk: float = 0.08,
    smf_holder_id: str = "SMF24-KS849",
    persistence_window: int = 3,
) -> ShieldedQMDPController:
    """Build a ShieldedQMDPController wired to deterministic mocks."""
    return ShieldedQMDPController(
        belief_estimator=_MockBeliefEstimator(distribution),
        tail_risk_model=_MockTailRiskModel(tail_risk),
        tau_entropy=tau_entropy,
        tau_risk=tau_risk,
        smf_holder_id=smf_holder_id,
        seed=42,
        persistence_window=persistence_window,
        action_value_fn=_mock_action_values,
    )


# --------------------------------------------------------------------- #
# Constructor validation                                                  #
# --------------------------------------------------------------------- #


class TestControllerInit:
    """ShieldedQMDPController input-validation invariants."""

    def test_tau_entropy_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="tau_entropy must be positive"):
            _make_controller(np.array([0.25, 0.25, 0.25, 0.25]), 0.0, tau_entropy=0.0)

    def test_tau_entropy_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="tau_entropy must be positive"):
            _make_controller(np.array([0.25, 0.25, 0.25, 0.25]), 0.0, tau_entropy=-0.1)

    def test_tau_risk_must_be_in_unit_interval(self) -> None:
        with pytest.raises(ValueError, match=r"tau_risk must be in \[0, 1\]"):
            _make_controller(np.array([0.25, 0.25, 0.25, 0.25]), 0.0, tau_risk=1.5)

    def test_tau_risk_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"tau_risk must be in \[0, 1\]"):
            _make_controller(np.array([0.25, 0.25, 0.25, 0.25]), 0.0, tau_risk=-0.01)

    def test_smf_holder_id_must_be_non_empty_string(self) -> None:
        with pytest.raises(ValueError, match="smf_holder_id must be a non-empty"):
            _make_controller(np.array([0.25, 0.25, 0.25, 0.25]), 0.0, smf_holder_id="")

    def test_smf_holder_id_whitespace_rejected(self) -> None:
        with pytest.raises(ValueError, match="smf_holder_id must be a non-empty"):
            _make_controller(np.array([0.25, 0.25, 0.25, 0.25]), 0.0, smf_holder_id="   ")


# --------------------------------------------------------------------- #
# commit() happy path + gate-driven escalations                           #
# --------------------------------------------------------------------- #


class TestControllerCommit:
    """End-to-end commit() flow with mocks."""

    def test_commit_happy_path_all_gates_pass(self) -> None:
        """Low entropy, low tail risk → COMMIT, chosen_action_index = 2."""
        controller = _make_controller(
            distribution=np.array([0.97, 0.01, 0.01, 0.01]),  # concentrated → low H
            tail_risk=0.02,
            tau_entropy=1.0,
            tau_risk=0.08,
        )
        obs = np.array([1.0, 2.0, 3.0])
        decision = controller.commit(obs)
        assert decision.action == ShieldAction.COMMIT
        assert decision.chosen_action_index == 2
        assert decision.override_reason == OverrideReason.NONE
        assert decision.gate_result.overall_pass is True
        assert decision.audit_snapshot.shield_action == ShieldAction.COMMIT

    def test_commit_entropy_exceeded_escalates(self) -> None:
        """High entropy → ESCALATE with ENTROPY_EXCEEDED."""
        controller = _make_controller(
            distribution=np.array([0.25, 0.25, 0.25, 0.25]),  # uniform → H = log(4)
            tail_risk=0.02,
            tau_entropy=1.0,  # log(4) ≈ 1.386 > 1.0
            tau_risk=0.08,
        )
        decision = controller.commit(np.array([0.0]))
        assert decision.action == ShieldAction.ESCALATE
        assert decision.override_reason == OverrideReason.ENTROPY_EXCEEDED
        assert decision.chosen_action_index is None

    def test_commit_tail_risk_exceeded_escalates(self) -> None:
        controller = _make_controller(
            distribution=np.array([0.97, 0.01, 0.01, 0.01]),
            tail_risk=0.15,
            tau_entropy=1.0,
            tau_risk=0.08,
        )
        decision = controller.commit(np.array([0.0]))
        assert decision.action == ShieldAction.ESCALATE
        assert decision.override_reason == OverrideReason.TAIL_RISK_EXCEEDED

    def test_commit_with_conformal_point_score_failed(self) -> None:
        """Supplying conformal outputs activates Layers 1+2."""
        controller = _make_controller(
            distribution=np.array([0.97, 0.01, 0.01, 0.01]),
            tail_risk=0.02,
        )
        decision = controller.commit(
            observation=np.array([0.0]),
            conformal_point=0.60,  # < theta → point gate fails
            conformal_lower=0.55,
            theta=0.75,
        )
        assert decision.action == ShieldAction.ESCALATE
        assert decision.override_reason == OverrideReason.POINT_SCORE_FAILED

    def test_commit_with_conformal_lower_bound_failed(self) -> None:
        controller = _make_controller(
            distribution=np.array([0.97, 0.01, 0.01, 0.01]),
            tail_risk=0.02,
        )
        decision = controller.commit(
            observation=np.array([0.0]),
            conformal_point=0.80,
            conformal_lower=0.60,  # < theta → lower gate fails
            theta=0.75,
        )
        assert decision.action == ShieldAction.ESCALATE
        assert decision.override_reason == OverrideReason.LOWER_BOUND_FAILED

    def test_commit_accepts_pre_computed_belief(self) -> None:
        """When `belief=` is supplied, estimator.belief() is not called."""
        controller = _make_controller(
            distribution=np.array([0.97, 0.01, 0.01, 0.01]),  # won't be used
            tail_risk=0.02,
        )
        explicit_belief = _MockBelief(
            distribution=np.array([0.10, 0.80, 0.05, 0.05])
        )
        decision = controller.commit(belief=explicit_belief)
        assert decision.action == ShieldAction.COMMIT
        # Audit snapshot should reflect the supplied belief, not the mock's
        np.testing.assert_array_almost_equal(
            decision.audit_snapshot.belief_vector,
            np.array([0.10, 0.80, 0.05, 0.05]),
        )

    def test_commit_requires_observation_or_belief(self) -> None:
        controller = _make_controller(
            distribution=np.array([0.97, 0.01, 0.01, 0.01]),
            tail_risk=0.02,
        )
        with pytest.raises(ValueError, match="observation.*or.*belief"):
            controller.commit()

    def test_commit_caller_context_merged_into_audit(self) -> None:
        controller = _make_controller(
            distribution=np.array([0.97, 0.01, 0.01, 0.01]),
            tail_risk=0.02,
        )
        decision = controller.commit(
            observation=np.array([0.0]),
            caller_context={"transaction_id": "TXN-00042"},
        )
        ctx = decision.audit_snapshot.caller_context
        assert ctx["smf_holder_id"] == "SMF24-KS849"
        assert ctx["transaction_id"] == "TXN-00042"

    def test_commit_active_sensing_fires_after_3_consecutive_high_entropy(self) -> None:
        """3 consecutive high-entropy observations → ACTIVE_SENSING_REQUIRED."""
        # Use entropy = log(4) ≈ 1.386; set tau_entropy below that (0.5)
        # but set entropy_max for the gate at log(4)+0.1 so entropy gate
        # itself passes — we want the sensor to fire, not the gate.
        controller = ShieldedQMDPController(
            belief_estimator=_MockBeliefEstimator(np.array([0.25, 0.25, 0.25, 0.25])),
            tail_risk_model=_MockTailRiskModel(0.02),
            tau_entropy=1.5,   # entropy = log(4) ≈ 1.386 < 1.5 → gate passes
            tau_risk=0.08,
            smf_holder_id="SMF24-KS849",
            persistence_window=3,
            action_value_fn=_mock_action_values,
        )
        # But sensor's internal tau_entropy = 1.5 same as gate's tau_entropy,
        # so entropy=1.386 does NOT exceed it. Need separate tau.
        # Rebuild with tau_entropy such that gate passes but we still want to
        # exercise the active-sensing path explicitly.
        controller._sensor = ActiveSensingDetector(tau_entropy=1.0, persistence_window=3)

        # Three observations at entropy = log(4) ≈ 1.386 > 1.0
        d1 = controller.commit(np.array([0.0]))
        d2 = controller.commit(np.array([0.0]))
        d3 = controller.commit(np.array([0.0]))
        # Gate passes (entropy ≤ 1.5), but on 3rd observation the detector fires
        assert d1.action == ShieldAction.COMMIT
        assert d2.action == ShieldAction.COMMIT
        assert d3.action == ShieldAction.ESCALATE
        assert d3.override_reason == OverrideReason.ACTIVE_SENSING_REQUIRED


# --------------------------------------------------------------------- #
# ActiveSensingDetector unit coverage                                     #
# --------------------------------------------------------------------- #


class TestActiveSensingDetector:
    """Standalone unit tests for the persistence detector."""

    def test_tau_entropy_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="tau_entropy must be positive"):
            ActiveSensingDetector(tau_entropy=0.0)

    def test_persistence_window_must_be_at_least_one(self) -> None:
        with pytest.raises(ValueError, match="persistence_window must be >= 1"):
            ActiveSensingDetector(tau_entropy=1.0, persistence_window=0)

    def test_does_not_fire_before_full_window(self) -> None:
        detector = ActiveSensingDetector(tau_entropy=1.0, persistence_window=3)
        assert detector.observe(1.5) is False
        assert detector.observe(1.5) is False

    def test_fires_on_third_consecutive_high_entropy(self) -> None:
        detector = ActiveSensingDetector(tau_entropy=1.0, persistence_window=3)
        detector.observe(1.5)
        detector.observe(1.5)
        assert detector.observe(1.5) is True

    def test_does_not_fire_if_window_contains_low_entropy(self) -> None:
        detector = ActiveSensingDetector(tau_entropy=1.0, persistence_window=3)
        detector.observe(1.5)
        detector.observe(0.5)  # breaks the streak
        assert detector.observe(1.5) is False

    def test_reset_clears_history(self) -> None:
        detector = ActiveSensingDetector(tau_entropy=1.0, persistence_window=3)
        detector.observe(1.5)
        detector.observe(1.5)
        detector.reset()
        assert detector.history == ()
        assert detector.observe(1.5) is False
        assert detector.observe(1.5) is False

    def test_history_property_rolls_at_window_size(self) -> None:
        detector = ActiveSensingDetector(tau_entropy=1.0, persistence_window=3)
        detector.observe(1.1)
        detector.observe(1.2)
        detector.observe(1.3)
        detector.observe(1.4)
        # After 4 observations with window=3, oldest is dropped
        assert detector.history == (1.2, 1.3, 1.4)
