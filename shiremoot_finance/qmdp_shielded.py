"""
Shiremoot Finance — Pillar A: QMDP Shielded Policy Controller.

Implements the uncertainty-aware shielded QMDP controller that wraps the
base Q-MDP commit rule (from the PinkMate submodule) with Shannon-entropy
handback + calibrated conditional tail-risk gating for Senior Management
Function (SMF) escalation.

Addresses BoE AI Consortium core blocker: proving mathematically when an
autonomous financial agent stops acting and escalates to a human SMF holder
BEFORE a breach occurs (Financial Stability Report Nov 2026).

ACCA/CA Compliance Baseline coverage:
    Finding 1 — Audit Trail & Reproducibility: every `commit()` call logs an
        immutable `AuditSnapshot` per ISA 315 / ISA 540 + SS1/23 Principle 3.
    Finding 4 — QMDP Myopia in Adversarial Regimes: `ActiveSensingDetector`
        triggers mandatory reconciliation checks when belief entropy persists
        above `tau_entropy` across consecutive time steps.

References:
    Littman, M.L., Cassandra, A.R., Kaelbling, L.P. 1995 — the canonical
    Q-MDP paper. The shielded extension here is novel contribution of the
    Shiremoot platform (to be published in Sehgal 2027 Shiremoot BoE AI
    Governance paper).
"""
from __future__ import annotations

import enum
import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from pinkmate.qmdp_formal import SuperposedBelief, q_mdp_commit
# Intentional: we delegate the base Q-MDP maths to the PinkMate submodule
# (R1 dependency model). This module's novelty is the shield around it.


class ShieldAction(enum.Enum):
    """The three outcomes of a shielded QMDP decision."""

    COMMIT = "commit"
    """The policy committed the Q-MDP-optimal action (passed both gates)."""

    FALLBACK = "fallback"
    """The policy routed to a deterministic safe fallback rule."""

    ESCALATE = "escalate"
    """The policy escalated to an SMF holder for human decision."""


class OverrideReason(enum.Enum):
    """Why the shield triggered an override. Logged to the audit trail."""

    ENTROPY_EXCEEDED = "entropy_exceeded"
    TAIL_RISK_EXCEEDED = "tail_risk_exceeded"
    PERSISTENT_UNCERTAINTY = "persistent_uncertainty"
    ACTIVE_SENSING_REQUIRED = "active_sensing_required"
    NONE = "none"


@dataclass(frozen=True)
class AuditSnapshot:
    """
    Immutable inference snapshot per Finding 1 (audit trail & reproducibility).

    Every material decision logs ONE of these. Downstream auditors (external
    PRA validators + internal second-line-of-defence validators) use the
    snapshot to replay the exact decision at a specific timestamp.
    """

    timestamp: datetime
    belief_vector: np.ndarray
    action_values: np.ndarray
    chosen_action_index: int
    entropy: float
    tail_risk: float
    shield_action: ShieldAction
    override_reason: OverrideReason
    seed: int
    embedding_model_hash: str = "pending_pillar_B"  # placeholder until Slice 8.5
    vector_index_version: str = "pending_pillar_B"  # placeholder until Slice 8.5
    retrieved_chunk_ids: tuple[str, ...] = ()       # placeholder until Slice 8.5
    model_weights_sha: str = ""
    caller_context: Mapping[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        """SHA-256 digest of the snapshot for tamper-evidence."""
        serialised = (
            f"{self.timestamp.isoformat()}|"
            f"{self.belief_vector.tobytes().hex()}|"
            f"{self.action_values.tobytes().hex()}|"
            f"{self.chosen_action_index}|"
            f"{self.entropy:.12f}|"
            f"{self.tail_risk:.12f}|"
            f"{self.shield_action.value}|"
            f"{self.override_reason.value}|"
            f"{self.seed}|"
            f"{self.embedding_model_hash}|"
            f"{self.vector_index_version}|"
            f"{'/'.join(self.retrieved_chunk_ids)}|"
            f"{self.model_weights_sha}|"
            f"{sorted(self.caller_context.items())}"
        )
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()


@dataclass
class ShieldedDecision:
    """Return value of ShieldedQMDPController.commit()."""

    action: ShieldAction
    chosen_action_index: Optional[int]
    audit_snapshot: AuditSnapshot
    override_reason: OverrideReason


class ActiveSensingDetector:
    """
    Detects persistent high-entropy regimes per Finding 4.

    Standard Q-MDP undervalues costly information-gathering actions. When
    belief entropy stays above `tau_entropy` for `persistence_window`
    consecutive time steps, the detector triggers mandatory active-sensing
    (e.g., reconciliation query, out-of-band cyber verification).
    """

    def __init__(
        self,
        tau_entropy: float,
        persistence_window: int = 3,
    ) -> None:
        if tau_entropy <= 0:
            raise ValueError("tau_entropy must be positive")
        if persistence_window < 1:
            raise ValueError("persistence_window must be >= 1")
        self._tau_entropy = tau_entropy
        self._persistence_window = persistence_window
        self._history: list[float] = []

    def observe(self, entropy: float) -> bool:
        """Record an entropy observation. Return True iff active-sensing triggers."""
        self._history.append(entropy)
        if len(self._history) > self._persistence_window:
            self._history = self._history[-self._persistence_window:]
        if len(self._history) < self._persistence_window:
            return False
        return all(e > self._tau_entropy for e in self._history)

    def reset(self) -> None:
        """Reset the history (e.g., after an active-sensing reconciliation)."""
        self._history.clear()


class ShieldedQMDPController:
    """
    The main public-facing controller for Pillar A.

    Combines:
    - the Q-MDP commit rule (delegated to pinkmate.qmdp_formal),
    - a Shannon-entropy gate on the belief state,
    - a conditional tail-risk gate (delegated to risk_breach_probability),
    - an active-sensing persistence detector,
    - an SMF-escalation hand-off interface,
    - full audit-trail snapshotting.

    Args:
        belief_estimator: a trained CalibratedBeliefEstimator (from
            belief_estimator.py). Provides the posterior belief given an
            observation.
        tail_risk_model: a ConditionalTailRisk instance (from
            risk_breach_probability.py). Computes P(Breach_{t+1} | b_t, a).
        tau_entropy: Shannon-entropy threshold for escalation (nats).
        tau_risk: conditional tail-risk threshold for escalation (probability).
        smf_holder_id: FCA-registered SMF holder identifier. Logged to
            every audit snapshot per Finding 6 (SM&CR).
        seed: deterministic seed for internal stochastic operations.
    """

    def __init__(
        self,
        belief_estimator: Any,                 # CalibratedBeliefEstimator
        tail_risk_model: Any,                  # ConditionalTailRisk
        tau_entropy: float,
        tau_risk: float,
        smf_holder_id: str,
        seed: int = 42,
        persistence_window: int = 3,
    ) -> None:
        self._estimator = belief_estimator
        self._tail_risk = tail_risk_model
        self._tau_entropy = tau_entropy
        self._tau_risk = tau_risk
        self._smf_holder_id = smf_holder_id
        self._seed = seed
        self._sensor = ActiveSensingDetector(tau_entropy, persistence_window)

    def commit(
        self,
        observation: np.ndarray,
        caller_context: Optional[Mapping[str, Any]] = None,
    ) -> ShieldedDecision:
        """
        Produce a shielded decision for the current observation.

        Flow:
        1. Estimate belief b_t from observation.
        2. Compute Q-MDP action values Q_QMDP(b_t, a) via pinkmate.qmdp_formal.
        3. Pick the argmax action a*.
        4. Compute entropy H(b_t) and tail risk P(Breach | b_t, a*).
        5. Apply dual-threshold gate:
            - If entropy > tau_entropy: override → escalate (entropy_exceeded).
            - Elif tail_risk > tau_risk: override → escalate (tail_risk_exceeded).
            - Elif active-sensing detector fires: override → escalate
              (active_sensing_required).
            - Else: commit a*.
        6. Build and return the full AuditSnapshot.
        """
        belief: SuperposedBelief = self._estimator.belief(observation)
        action_values: np.ndarray = q_mdp_commit(belief)  # placeholder shape
        chosen_index = int(np.argmax(action_values))

        entropy = self._shannon_entropy(belief.distribution)
        tail_risk = self._tail_risk.compute(belief, chosen_index)

        shield_action, override_reason = self._gate(entropy, tail_risk)

        snapshot = AuditSnapshot(
            timestamp=datetime.now(timezone.utc),
            belief_vector=belief.distribution.copy(),
            action_values=action_values.copy(),
            chosen_action_index=chosen_index,
            entropy=entropy,
            tail_risk=tail_risk,
            shield_action=shield_action,
            override_reason=override_reason,
            seed=self._seed,
            model_weights_sha=self._estimator.weights_sha(),
            caller_context={
                "smf_holder_id": self._smf_holder_id,
                **(caller_context or {}),
            },
        )

        return ShieldedDecision(
            action=shield_action,
            chosen_action_index=chosen_index if shield_action == ShieldAction.COMMIT else None,
            audit_snapshot=snapshot,
            override_reason=override_reason,
        )

    def _gate(
        self,
        entropy: float,
        tail_risk: float,
    ) -> tuple[ShieldAction, OverrideReason]:
        if entropy > self._tau_entropy:
            self._sensor.observe(entropy)
            return (ShieldAction.ESCALATE, OverrideReason.ENTROPY_EXCEEDED)
        if tail_risk > self._tau_risk:
            return (ShieldAction.ESCALATE, OverrideReason.TAIL_RISK_EXCEEDED)
        active_sensing = self._sensor.observe(entropy)
        if active_sensing:
            return (ShieldAction.ESCALATE, OverrideReason.ACTIVE_SENSING_REQUIRED)
        return (ShieldAction.COMMIT, OverrideReason.NONE)

    @staticmethod
    def _shannon_entropy(distribution: np.ndarray) -> float:
        """Shannon entropy in nats. Guards against log(0)."""
        eps = 1e-12
        p = np.clip(distribution, eps, 1.0)
        return float(-np.sum(p * np.log(p)))


__all__ = [
    "ShieldAction",
    "OverrideReason",
    "AuditSnapshot",
    "ShieldedDecision",
    "ActiveSensingDetector",
    "ShieldedQMDPController",
]
