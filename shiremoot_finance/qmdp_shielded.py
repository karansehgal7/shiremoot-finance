"""
Shiremoot Finance — Pillar A: QMDP Shielded Policy Controller.

Implements the uncertainty-aware shielded QMDP controller that wraps the
base Q-MDP commit rule (from the PinkMate submodule) with a four-layer
safety gate:

    Layer 1 — Point-score gate:         commit iff point_score  >= theta
    Layer 2 — Conservative lower-bound: commit iff lower_bound  >= theta
    Layer 3 — Shannon-entropy handback: commit iff H(b)         <= tau_entropy
    Layer 4 — Tail-risk gate:           commit iff P(breach)    <= tau_risk

Addresses BoE AI Consortium core blocker (Pillar A, Q1): proving
mathematically when an autonomous financial agent stops acting and
escalates to a human Senior Management Function (SMF) holder BEFORE a
breach occurs (BoE Financial Stability Report, November 2026).

ACCA/CA Compliance Baseline coverage:
    Finding 1 — Audit Trail & Reproducibility: every `commit()` call logs
        an immutable `AuditSnapshot` with a SHA-256 digest for
        tamper-evidence, per ISA 315 / ISA 540 + PRA SS1/23 Principle 3.
    Finding 4 — QMDP Myopia in Adversarial Regimes: the
        `ActiveSensingDetector` triggers mandatory reconciliation checks
        when belief entropy persists above `tau_entropy` across
        consecutive time steps. Full Q2 answer lands in Slice 8 Commit 8
        (`active_sensing_wrapper.py`).

References:
    Littman, M.L., Cassandra, A.R., Kaelbling, L.P. 1995 — the canonical
    Q-MDP paper. The four-layer shielded extension here is a novel
    contribution of the Shiremoot platform (to be published in the
    Sehgal 2027 Shiremoot BoE AI Governance paper).
"""
from __future__ import annotations

import enum
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Tuple

import numpy as np

try:
    from pinkmate.qmdp_formal import SuperposedBelief, q_mdp_commit
    _HAS_PINKMATE = True
except ImportError:
    _HAS_PINKMATE = False
    # Fallback types/stubs so this module imports cleanly in environments
    # where the pinkmate submodule is not yet installed (e.g., test envs
    # that inject their own belief + action_value_fn).
    SuperposedBelief = Any  # type: ignore[assignment,misc]

    def q_mdp_commit(belief: Any) -> np.ndarray:  # pragma: no cover
        raise ImportError(
            "pinkmate submodule is not installed; supply an explicit "
            "action_value_fn to ShieldedQMDPController to avoid this."
        )


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ShieldAction(enum.Enum):
    """The three terminal outcomes of a shielded QMDP decision."""

    COMMIT = "commit"
    """The policy committed the Q-MDP-optimal action (passed all active gates)."""

    FALLBACK = "fallback"
    """The policy routed to a deterministic safe fallback rule."""

    ESCALATE = "escalate"
    """The policy escalated to an SMF holder for human decision."""


class OverrideReason(enum.Enum):
    """Why the shield overrode the base QMDP decision. Logged to the audit trail."""

    NONE = "none"
    POINT_SCORE_FAILED = "point_score_failed"
    LOWER_BOUND_FAILED = "lower_bound_failed"
    ENTROPY_EXCEEDED = "entropy_exceeded"
    TAIL_RISK_EXCEEDED = "tail_risk_exceeded"
    PERSISTENT_UNCERTAINTY = "persistent_uncertainty"
    ACTIVE_SENSING_REQUIRED = "active_sensing_required"
    STATUTORY_GAN_GUARD = "statutory_gan_guard"      # Finding 3, enforced in Commit 6
    MANUAL_SMF_REQUEST = "manual_smf_request"


# ---------------------------------------------------------------------------
# Pure gate function + result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateResult:
    """
    Result of the four-layer pure gate evaluation.

    Layers 1 and 2 (point-score, lower-bound) are OPTIONAL: they evaluate
    only when both their input and `theta` are provided. When they are
    not evaluated, the corresponding `passes_*_gate` field is `None`.

    Overall pass requires EVERY evaluated layer to pass.
    """

    passes_point_gate: Optional[bool]
    passes_lower_gate: Optional[bool]
    passes_entropy_gate: bool
    passes_tail_risk_gate: bool
    overall_pass: bool
    first_failing_layer: Optional[str]

    @property
    def evaluated_layers(self) -> Tuple[str, ...]:
        """Names of the layers that were actually evaluated (non-None)."""
        layers: list[str] = []
        if self.passes_point_gate is not None:
            layers.append("point_score")
        if self.passes_lower_gate is not None:
            layers.append("lower_bound")
        layers.append("entropy")
        layers.append("tail_risk")
        return tuple(layers)


def _shannon_entropy(distribution: np.ndarray, eps: float = 1e-12) -> float:
    """
    Shannon entropy in nats, with numerical stability via eps-clipping.

        H(b) = -sum_s b(s) * log b(s)

    Edge-case contract:
        - Uniform distribution over k states → log(k) (within 1e-9)
        - Dirac (one-hot) belief → entropy → 0.0 (via eps clipping, approaches 0)
        - All-zero distribution → `ValueError`
        - Negative entries → `ValueError`
        - Empty distribution → `ValueError`

    Args:
        distribution: belief vector b in R^k with b_i >= 0 and sum(b_i) > 0.
        eps: floor to prevent log(0). Default 1e-12.

    Returns:
        Entropy in nats. Always >= 0.
    """
    arr = np.asarray(distribution, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("distribution must be non-empty")
    if np.any(arr < 0):
        raise ValueError("distribution must have non-negative entries")
    total = float(arr.sum())
    if total <= eps:
        raise ValueError(
            f"distribution must sum to a positive value (got sum={total!r})"
        )
    p = np.clip(arr, eps, 1.0)
    return float(-np.sum(p * np.log(p)))


def _gate(
    *,
    point_score: Optional[float],
    lower_bound: Optional[float],
    theta: Optional[float],
    entropy: float,
    entropy_max: float,
    tail_risk: float,
    tail_risk_max: float,
) -> GateResult:
    """
    Pure four-layer gate function (no side effects, no I/O, no state).

    Evaluates each layer in order:
        1. Point-score gate  (optional): point_score  >= theta
        2. Lower-bound gate  (optional): lower_bound  >= theta
        3. Entropy gate      (always):   entropy      <= entropy_max
        4. Tail-risk gate    (always):   tail_risk    <= tail_risk_max

    Layers 1 and 2 evaluate only when BOTH their input and `theta` are
    not-None. This allows Commit 4 (`conformal_gating.py`) to wire in
    conformal outputs when available, while Commit 2 unit tests exercise
    the reduced 2-layer mode cleanly.

    Overall-pass semantics: every evaluated layer must pass. The first
    failing layer (in evaluation order above) is recorded in
    `first_failing_layer`.

    Boundary semantics: gates are inclusive, i.e. `point == theta` passes.
    """
    passes_point: Optional[bool] = None
    passes_lower: Optional[bool] = None
    first_failing: Optional[str] = None

    # Layer 1: point-score gate
    if point_score is not None and theta is not None:
        passes_point = point_score >= theta
        if not passes_point:
            first_failing = "point_score"

    # Layer 2: conservative lower-bound gate (SS1/23 Principle 3)
    if lower_bound is not None and theta is not None:
        passes_lower = lower_bound >= theta
        if not passes_lower and first_failing is None:
            first_failing = "lower_bound"

    # Layer 3: Shannon-entropy handback (always evaluated)
    passes_entropy = entropy <= entropy_max
    if not passes_entropy and first_failing is None:
        first_failing = "entropy"

    # Layer 4: tail-risk gate (always evaluated)
    passes_tail_risk = tail_risk <= tail_risk_max
    if not passes_tail_risk and first_failing is None:
        first_failing = "tail_risk"

    evaluated: list[bool] = [
        v
        for v in (passes_point, passes_lower, passes_entropy, passes_tail_risk)
        if v is not None
    ]
    overall_pass = all(evaluated)

    return GateResult(
        passes_point_gate=passes_point,
        passes_lower_gate=passes_lower,
        passes_entropy_gate=passes_entropy,
        passes_tail_risk_gate=passes_tail_risk,
        overall_pass=overall_pass,
        first_failing_layer=first_failing,
    )


# ---------------------------------------------------------------------------
# AuditSnapshot (Finding 1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditSnapshot:
    """
    Immutable inference snapshot per Finding 1 (audit trail & reproducibility).

    Every material decision logs ONE of these. External PRA validators and
    internal second-line-of-defence validators use the snapshot to replay
    the exact decision at a specific timestamp per ISA 315 / ISA 540 +
    PRA SS1/23 Principle 3.

    The `digest()` method produces a SHA-256 of a canonical serialisation,
    enabling tamper-evident storage in append-only audit logs.
    """

    timestamp: datetime
    belief_vector: np.ndarray
    action_values: np.ndarray
    chosen_action_index: int
    entropy: float
    tail_risk: float
    point_score: Optional[float]
    lower_bound: Optional[float]
    theta: Optional[float]
    shield_action: ShieldAction
    override_reason: OverrideReason
    seed: int
    embedding_model_hash: str = "pending_pillar_B"
    vector_index_version: str = "pending_pillar_B"
    retrieved_chunk_ids: Tuple[str, ...] = ()
    model_weights_sha: str = ""
    caller_context: Mapping[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        """
        SHA-256 digest of the snapshot for tamper-evidence.

        Canonical serialisation uses explicit float precision and sorted
        caller_context keys so the digest is deterministic across process
        launches and OS boundaries. This is the Finding 1 enforcement
        point: downstream commits (Commit 7 supervisory_override) compare
        digests to detect tampering between generation and SMF review.
        """
        ctx_sorted = sorted(
            (str(k), str(v)) for k, v in self.caller_context.items()
        )
        serialised = (
            f"{self.timestamp.isoformat()}|"
            f"{self.belief_vector.tobytes().hex()}|"
            f"{self.action_values.tobytes().hex()}|"
            f"{self.chosen_action_index}|"
            f"{self.entropy:.12f}|"
            f"{self.tail_risk:.12f}|"
            f"{'na' if self.point_score is None else f'{self.point_score:.12f}'}|"
            f"{'na' if self.lower_bound is None else f'{self.lower_bound:.12f}'}|"
            f"{'na' if self.theta is None else f'{self.theta:.12f}'}|"
            f"{self.shield_action.value}|"
            f"{self.override_reason.value}|"
            f"{self.seed}|"
            f"{self.embedding_model_hash}|"
            f"{self.vector_index_version}|"
            f"{'/'.join(self.retrieved_chunk_ids)}|"
            f"{self.model_weights_sha}|"
            f"{ctx_sorted}"
        )
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# ShieldedDecision — commit() return value
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShieldedDecision:
    """Return value of `ShieldedQMDPController.commit()`."""

    action: ShieldAction
    chosen_action_index: Optional[int]
    gate_result: GateResult
    audit_snapshot: AuditSnapshot
    override_reason: OverrideReason


# ---------------------------------------------------------------------------
# ActiveSensingDetector (Finding 4 — Q2 preview)
# ---------------------------------------------------------------------------


class ActiveSensingDetector:
    """
    Detects persistent high-entropy regimes per Finding 4 (Q2 preview).

    Standard Q-MDP undervalues costly information-gathering actions. When
    belief entropy stays strictly above `tau_entropy` for
    `persistence_window` consecutive time steps, the detector fires,
    triggering mandatory active-sensing (reconciliation query,
    out-of-band cyber verification, etc.).

    The full Q2 answer — entropy-penalised active-sensing policy +
    TelemetryPoisoningDetector + LDI 2022 shock scenario — lands in
    Slice 8 Commit 8 (`active_sensing_wrapper.py`). This class is the
    MVP hook for that commit.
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
        """Record an entropy observation. Return True iff active-sensing fires."""
        self._history.append(entropy)
        if len(self._history) > self._persistence_window:
            self._history = self._history[-self._persistence_window:]
        if len(self._history) < self._persistence_window:
            return False
        return all(e > self._tau_entropy for e in self._history)

    def reset(self) -> None:
        """Reset the history (e.g., after an active-sensing reconciliation)."""
        self._history.clear()

    @property
    def history(self) -> Tuple[float, ...]:
        """Current entropy history (newest last)."""
        return tuple(self._history)


# ---------------------------------------------------------------------------
# ShieldedQMDPController — the main orchestrator
# ---------------------------------------------------------------------------


class ShieldedQMDPController:
    """
    The main public-facing controller for Pillar A (Q1).

    Combines:
        - the Q-MDP commit rule (delegated to `pinkmate.qmdp_formal`),
        - a Shannon-entropy gate on the belief state (Layer 3),
        - a conditional tail-risk gate (Layer 4; delegated to
          `risk_breach_probability.py`),
        - optional point-score + conservative lower-bound gates
          (Layers 1-2; wired in Commit 4 via `conformal_gating.py`),
        - an active-sensing persistence detector (Finding 4, Q2 preview),
        - an SMF-escalation hand-off interface (Commit 7),
        - full audit-trail snapshotting with SHA-256 tamper-evidence
          (Finding 1).

    Interface stability: this class's public API (constructor signature +
    `commit()` keyword arguments) is the integration contract that
    Commits 3, 4, 5, 6, 7 build against. Changes here after Commit 2
    require a cross-module review.

    Args:
        belief_estimator: a trained `CalibratedBeliefEstimator` (from
            `belief_estimator.py`). Provides the posterior belief given
            an observation. Must expose `.belief(observation) ->
            SuperposedBelief` and optionally `.weights_sha() -> str`.
        tail_risk_model: a `ConditionalTailRisk` instance (from
            `risk_breach_probability.py`). Must expose
            `.compute(belief, chosen_action_index) -> float`.
        tau_entropy: Shannon-entropy threshold for escalation (nats).
            Must be > 0.
        tau_risk: conditional tail-risk threshold for escalation
            (probability). Must be in [0, 1].
        smf_holder_id: FCA-registered SMF holder identifier. Logged to
            every audit snapshot per Finding 6 (SM&CR). Must be
            non-empty.
        seed: deterministic seed for internal stochastic operations.
        persistence_window: how many consecutive steps of entropy
            exceedance trigger active-sensing (Finding 4).
        action_value_fn: optional callable overriding `pinkmate.q_mdp_commit`
            for testing or alternative action-value sources.
    """

    def __init__(
        self,
        belief_estimator: Any,
        tail_risk_model: Any,
        tau_entropy: float,
        tau_risk: float,
        smf_holder_id: str,
        seed: int = 42,
        persistence_window: int = 3,
        action_value_fn: Optional[Callable[[Any], np.ndarray]] = None,
    ) -> None:
        if tau_entropy <= 0:
            raise ValueError("tau_entropy must be positive")
        if not 0.0 <= tau_risk <= 1.0:
            raise ValueError(f"tau_risk must be in [0, 1] (got {tau_risk!r})")
        if not isinstance(smf_holder_id, str) or not smf_holder_id.strip():
            raise ValueError("smf_holder_id must be a non-empty string")

        self._estimator = belief_estimator
        self._tail_risk = tail_risk_model
        self._tau_entropy = tau_entropy
        self._tau_risk = tau_risk
        self._smf_holder_id = smf_holder_id
        self._seed = seed
        self._sensor = ActiveSensingDetector(tau_entropy, persistence_window)
        self._action_value_fn = action_value_fn or q_mdp_commit

    def commit(
        self,
        observation: Optional[np.ndarray] = None,
        *,
        belief: Optional[Any] = None,
        conformal_point: Optional[float] = None,
        conformal_lower: Optional[float] = None,
        conformal_upper: Optional[float] = None,  # noqa: ARG002 (reserved for Commit 4)
        theta: Optional[float] = None,
        caller_context: Optional[Mapping[str, Any]] = None,
    ) -> ShieldedDecision:
        """
        Produce a shielded decision for the current observation (or belief).

        Flow:
            1. Resolve belief (from observation via estimator, or supplied).
            2. Compute Q-MDP action values via `action_value_fn`.
            3. Pick argmax action index.
            4. Compute entropy H(b) and tail risk P(breach | b, a*).
            5. Run pure four-layer gate: `_gate(...)`.
            6. Observe entropy in the active-sensing detector (side effect).
            7. Resolve shield action + override reason.
            8. Build and return the AuditSnapshot.

        Accepts EITHER `observation` (will call `belief_estimator.belief()`)
        OR a pre-computed `belief` (for testing / downstream integration).

        Conformal gating inputs (`conformal_point`, `conformal_lower`,
        `theta`) are OPTIONAL. When supplied, Layers 1+2 of the gate
        activate. When omitted, only Layers 3+4 apply.
        """
        if belief is None and observation is None:
            raise ValueError("either `observation` or `belief` must be supplied")
        if belief is None:
            belief = self._estimator.belief(observation)

        action_values = np.asarray(self._action_value_fn(belief), dtype=np.float64)
        chosen_index = int(np.argmax(action_values))

        entropy = _shannon_entropy(belief.distribution)
        tail_risk = float(self._tail_risk.compute(belief, chosen_index))

        gate_result = _gate(
            point_score=conformal_point,
            lower_bound=conformal_lower,
            theta=theta,
            entropy=entropy,
            entropy_max=self._tau_entropy,
            tail_risk=tail_risk,
            tail_risk_max=self._tau_risk,
        )

        # Active-sensing observation is intentionally kept OUT of the pure
        # gate so the gate remains deterministic and unit-testable.
        active_sensing_fires = self._sensor.observe(entropy)

        shield_action, override_reason = self._resolve_action(
            gate_result, active_sensing_fires
        )

        weights_sha = (
            self._estimator.weights_sha()
            if hasattr(self._estimator, "weights_sha")
            else ""
        )

        snapshot = AuditSnapshot(
            timestamp=datetime.now(timezone.utc),
            belief_vector=np.asarray(
                belief.distribution, dtype=np.float64
            ).copy(),
            action_values=action_values.copy(),
            chosen_action_index=chosen_index,
            entropy=entropy,
            tail_risk=tail_risk,
            point_score=conformal_point,
            lower_bound=conformal_lower,
            theta=theta,
            shield_action=shield_action,
            override_reason=override_reason,
            seed=self._seed,
            model_weights_sha=weights_sha,
            caller_context={
                "smf_holder_id": self._smf_holder_id,
                **(caller_context or {}),
            },
        )

        return ShieldedDecision(
            action=shield_action,
            chosen_action_index=(
                chosen_index if shield_action == ShieldAction.COMMIT else None
            ),
            gate_result=gate_result,
            audit_snapshot=snapshot,
            override_reason=override_reason,
        )

    @staticmethod
    def _resolve_action(
        gate_result: GateResult,
        active_sensing_fires: bool,
    ) -> Tuple[ShieldAction, OverrideReason]:
        """
        Map gate result + active-sensing signal to (shield_action, reason).

        Precedence (deterministic):
            1. Any gate layer failure → ESCALATE with matching reason
            2. Active-sensing fires → ESCALATE with ACTIVE_SENSING_REQUIRED
            3. All gates pass + no active-sensing → COMMIT with NONE
        """
        if not gate_result.overall_pass:
            reason_map = {
                "point_score": OverrideReason.POINT_SCORE_FAILED,
                "lower_bound": OverrideReason.LOWER_BOUND_FAILED,
                "entropy": OverrideReason.ENTROPY_EXCEEDED,
                "tail_risk": OverrideReason.TAIL_RISK_EXCEEDED,
            }
            layer = gate_result.first_failing_layer or ""
            return (ShieldAction.ESCALATE, reason_map.get(layer, OverrideReason.NONE))

        if active_sensing_fires:
            return (ShieldAction.ESCALATE, OverrideReason.ACTIVE_SENSING_REQUIRED)

        return (ShieldAction.COMMIT, OverrideReason.NONE)

    @staticmethod
    def _shannon_entropy(distribution: np.ndarray) -> float:
        """Thin wrapper for backward compatibility + direct testing."""
        return _shannon_entropy(distribution)


__all__ = [
    "ShieldAction",
    "OverrideReason",
    "GateResult",
    "AuditSnapshot",
    "ShieldedDecision",
    "ActiveSensingDetector",
    "ShieldedQMDPController",
    "_gate",
    "_shannon_entropy",
]
