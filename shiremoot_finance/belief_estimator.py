"""
Shiremoot Finance — Pillar A: Calibrated Belief Estimator with Champion-Challenger Verdict.

Provides the posterior-belief-distribution estimator that the ShieldedQMDPController
consumes. The champion is a GBDT trained with focal loss + temperature-scaled
calibration; the challenger is a logistic regression baseline for SS1/23 Principle 4
parsimony enforcement.

ACCA/CA Compliance Baseline coverage:
    Finding 2 — Conceptual Soundness vs Over-Parameterisation (SS1/23 Principle 4):
        The GBDT champion is permitted into deployment ONLY if it exceeds the
        logistic challenger by `delta_min` (default 0.03 AUC out-of-time) with
        bootstrap-CI statistical significance.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# Delegated to the submodule's existing imbalance-aware ML conventions:
# pinkmate.ml.ensemble provides the focal-loss GBDT baseline.
from pinkmate.ml.ensemble import CalibratedGBDT  # placeholder import
from pinkmate.qmdp_formal import SuperposedBelief


@dataclass(frozen=True)
class ChampionChallengerVerdict:
    """
    Verdict from the champion-challenger comparison per Finding 2.

    `deploy` is True iff `champion_auc_oot >= challenger_auc_oot + delta_min`
    AND the 95% bootstrap CI for the delta excludes 0.
    """

    champion_auc_oot: float
    challenger_auc_oot: float
    delta_min: float
    delta_observed: float
    bootstrap_ci_lower: float
    bootstrap_ci_upper: float
    deploy: bool

    def __post_init__(self) -> None:
        expected = (
            self.delta_observed >= self.delta_min
            and self.bootstrap_ci_lower > 0.0
        )
        if expected != self.deploy:
            raise ValueError(
                f"Verdict inconsistency: deploy={self.deploy} contradicts "
                f"delta_observed={self.delta_observed} vs delta_min={self.delta_min} "
                f"and bootstrap_ci_lower={self.bootstrap_ci_lower}"
            )


class LogisticBeliefChallenger:
    """
    The SS1/23 Principle 4 parsimony challenger.

    A plain logistic regression with no interaction terms. If this challenger
    matches the GBDT champion within `delta_min`, Finding 2 mandates rejecting
    the champion in favour of the simpler baseline (regulatory parsimony).
    """

    def __init__(self, seed: int = 42) -> None:
        from sklearn.linear_model import LogisticRegression
        self._model = LogisticRegression(
            penalty="l2",
            solver="liblinear",
            random_state=seed,
        )
        self._trained = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticBeliefChallenger":
        self._model.fit(X, y)
        self._trained = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("Challenger not trained — call .fit() first.")
        return self._model.predict_proba(X)[:, 1]


class CalibratedBeliefEstimator:
    """
    The champion GBDT estimator with temperature-scaled calibration.

    Public surface:
        .fit(records, seed) -> CalibratedBeliefEstimator
        .belief(observation) -> SuperposedBelief
        .weights_sha() -> str (for AuditSnapshot)
        .champion_challenger_verdict -> ChampionChallengerVerdict

    The `.belief()` method returns a SuperposedBelief (imported from PinkMate)
    whose distribution is the calibrated posterior over latent regimes.
    """

    def __init__(
        self,
        gbdt: CalibratedGBDT,
        challenger: LogisticBeliefChallenger,
        verdict: ChampionChallengerVerdict,
        state_labels: Sequence[str],
    ) -> None:
        self._gbdt = gbdt
        self._challenger = challenger
        self._verdict = verdict
        self._state_labels = tuple(state_labels)

    @classmethod
    def fit(
        cls,
        records: Sequence[Any],                  # ModelInventoryRecord
        seed: int = 42,
        delta_min: float = 0.03,
        bootstrap_samples: int = 200,
    ) -> "CalibratedBeliefEstimator":
        """
        Train champion + challenger, compute verdict, return an estimator.

        Raises ValueError if the verdict rejects the champion (Finding 2).
        """
        X_train, y_train, X_oot, y_oot, labels = cls._split(records, seed)

        # Champion
        champion = CalibratedGBDT(seed=seed).fit(X_train, y_train)

        # Challenger
        challenger = LogisticBeliefChallenger(seed=seed).fit(X_train, y_train)

        # Out-of-time AUC comparison
        from sklearn.metrics import roc_auc_score
        champ_auc = roc_auc_score(y_oot, champion.predict_proba(X_oot))
        chall_auc = roc_auc_score(y_oot, challenger.predict_proba(X_oot))
        delta = champ_auc - chall_auc

        # Bootstrap CI for the delta
        rng = np.random.default_rng(seed)
        boot_deltas: list[float] = []
        n_oot = len(y_oot)
        for _ in range(bootstrap_samples):
            idx = rng.integers(0, n_oot, size=n_oot)
            champion_auc = roc_auc_score(y_oot[idx], champion.predict_proba(X_oot[idx]))
            challenger_auc = roc_auc_score(y_oot[idx], challenger.predict_proba(X_oot[idx]))
            boot_deltas.append(champion_auc - challenger_auc)
        ci_lo = float(np.quantile(boot_deltas, 0.025))
        ci_hi = float(np.quantile(boot_deltas, 0.975))

        deploy = (delta >= delta_min) and (ci_lo > 0.0)

        verdict = ChampionChallengerVerdict(
            champion_auc_oot=float(champ_auc),
            challenger_auc_oot=float(chall_auc),
            delta_min=delta_min,
            delta_observed=float(delta),
            bootstrap_ci_lower=ci_lo,
            bootstrap_ci_upper=ci_hi,
            deploy=deploy,
        )
        if not deploy:
            raise ValueError(
                f"Finding 2 block: GBDT champion did not meet delta_min={delta_min}. "
                f"delta_observed={delta:.4f}, 95% CI [{ci_lo:.4f}, {ci_hi:.4f}]. "
                f"Deployment rejected per SS1/23 Principle 4 parsimony."
            )
        return cls(champion, challenger, verdict, labels)

    def belief(self, observation: np.ndarray) -> SuperposedBelief:
        """Return the calibrated posterior belief given an observation."""
        probs = self._gbdt.predict_proba_distribution(observation.reshape(1, -1))
        distribution = probs.ravel()
        distribution = distribution / distribution.sum()  # safety normalize
        return SuperposedBelief(
            distribution=distribution,
            state_labels=self._state_labels,
        )

    def weights_sha(self) -> str:
        """SHA-256 of serialised champion weights — for AuditSnapshot (Finding 1)."""
        import pickle
        payload = pickle.dumps(self._gbdt)
        return hashlib.sha256(payload).hexdigest()

    @property
    def champion_challenger_verdict(self) -> ChampionChallengerVerdict:
        return self._verdict

    # --- internal helpers ---

    @staticmethod
    def _split(
        records: Sequence[Any],
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
        """
        Deterministic chronological split: first 70% for training, final 30%
        for out-of-time validation. Delegated to records' intrinsic
        chronology (validation_date field).
        """
        raise NotImplementedError(
            "Chronological split implementation deferred to Slice 8 impl phase"
        )


__all__ = [
    "ChampionChallengerVerdict",
    "LogisticBeliefChallenger",
    "CalibratedBeliefEstimator",
]
