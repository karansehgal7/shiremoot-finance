"""
Shiremoot Finance — Pillar A: Conditional Tail Risk.

Computes P(Breach_{t+1} | b_t, a_t) as a weighted sum over the latent states
in the SuperposedBelief, times a pluggable per-state breach model.

Mathematical form:
    P(Breach_{t+1} | b_t, a_t) = Σ_s b_t(s) · P(Breach_{t+1} | S_t = s, a_t)

This is the input to the ShieldedQMDPController's tail-risk gate. If this
probability exceeds `tau_risk`, the shield fires an escalation.

ACCA/CA Compliance Baseline coverage:
    Finding 3 — Synthetic Data Circularity: the breach model carries a
        `trained_on_synthetic` flag. The shield controller refuses commits
        when the flag is True AND the deployment context is statutory
        (eg. IFRS 9 ECL computation) without an SMF-signed waiver.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from pinkmate.qmdp_formal import SuperposedBelief


class PerStateBreachModel(Protocol):
    """
    Interface for a per-state breach probability model.

    Given a latent-state index and an action index, returns the probability
    that a breach occurs at time t+1 conditional on being in that state and
    taking that action.
    """

    trained_on_synthetic: bool

    def probability(self, state_index: int, action_index: int) -> float:
        """Return P(Breach_{t+1} | S_t = state_index, a_t = action_index)."""
        ...


@dataclass(frozen=True)
class TailRiskEstimate:
    """The result of a single ConditionalTailRisk.compute() call."""

    tail_risk: float
    per_state_contributions: np.ndarray    # weighted probabilities per state
    chosen_action_index: int
    breach_model_trained_on_synthetic: bool


class LogisticBreachModel:
    """
    Simple logistic-regression per-state breach model for the Slice 8 MVP.

    Slice 9 (Shiremoot Fairness) replaces this with a calibrated neural
    temporal breach model. For the MVP we need a deterministic, auditable
    baseline.

    Attributes:
        trained_on_synthetic: True if the training data came (even partially)
            from a synthetic generator. Finding 3 blocks statutory use.
    """

    def __init__(
        self,
        coefficients: np.ndarray,        # shape (n_states, n_actions)
        trained_on_synthetic: bool,
    ) -> None:
        self._coef = coefficients
        self.trained_on_synthetic = trained_on_synthetic

    def probability(self, state_index: int, action_index: int) -> float:
        logit = float(self._coef[state_index, action_index])
        return float(1.0 / (1.0 + np.exp(-logit)))


class ConditionalTailRisk:
    """
    Computes P(Breach_{t+1} | b_t, a_t) for the shielded controller.

    Example:
        tail_risk = ConditionalTailRisk(breach_model=my_breach_model)
        estimate = tail_risk.compute(belief=my_belief, chosen_action_index=2)
        if estimate.tail_risk > 0.08:
            escalate_to_smf()
    """

    def __init__(self, breach_model: PerStateBreachModel) -> None:
        self._model = breach_model

    def compute(
        self,
        belief: SuperposedBelief,
        chosen_action_index: int,
    ) -> TailRiskEstimate:
        """Compute weighted P(Breach) over the belief distribution."""
        dist = belief.distribution
        n_states = dist.shape[0]
        per_state = np.array([
            dist[s] * self._model.probability(s, chosen_action_index)
            for s in range(n_states)
        ])
        tail_risk = float(per_state.sum())
        return TailRiskEstimate(
            tail_risk=tail_risk,
            per_state_contributions=per_state,
            chosen_action_index=chosen_action_index,
            breach_model_trained_on_synthetic=self._model.trained_on_synthetic,
        )

    def compute_scalar(
        self,
        belief: SuperposedBelief,
        chosen_action_index: int,
    ) -> float:
        """Convenience: return just the scalar tail-risk for the shield gate."""
        return self.compute(belief, chosen_action_index).tail_risk


__all__ = [
    "PerStateBreachModel",
    "TailRiskEstimate",
    "LogisticBreachModel",
    "ConditionalTailRisk",
]
