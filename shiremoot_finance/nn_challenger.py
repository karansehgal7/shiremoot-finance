"""
Shiremoot Finance — Pillar C: PyTorch NN Challenger (Commit 5).

Introduces a small PyTorch MLP as the challenger model against the
Commit 3 SMOTE + stacked-ensemble champion, and the bootstrap-CI
machinery to decide champion vs challenger under SS1/23 Principle 3
conservatism-in-use.

Contract:
    champion_scores  : np.ndarray, shape (n,), probability of positive class
    challenger_scores: np.ndarray, shape (n,), probability of positive class
    y_true           : np.ndarray, shape (n,), {0, 1}

    comparator = BootstrapComparator(n_boot=1000, seed=42)
    verdict = comparator.compare(
        champion_scores, challenger_scores, y_true,
        metric="f1",
        conformal_decision=decision,   # optional: Commit 4 ConformalDecision
    )

    verdict.outcome in {CHAMPION_WINS, CHALLENGER_WINS, INCONCLUSIVE}
    verdict.forced_by_parsimony is True iff conformal_decision.parsimony_flag
        was True (Finding 2 cascade — SS1/23 P3 bite).

ACCA/CA Compliance Baseline coverage:
    Finding 2 — Parsimony cascade: when the regulatory conformal gate
        flags the interval as too wide, neither champion nor challenger
        can be defended; the verdict is forced to INCONCLUSIVE regardless
        of the bootstrap CI.
    Finding 4 — Champion-challenger competition evidence: every verdict
        carries its bootstrap CI, metric name, and seed, so the audit
        trail is reproducible.

References:
    - Roadmap: docs/shiremoot_finance_slice_8_commit_roadmap.md v2.2 §6 Slice 9
    - PRA SS1/23 Principle 3 (conservatism-in-use)
    - Commit 4 (conformal_gating.py) parsimony_flag
    - Efron & Tibshirani (1993), An Introduction to the Bootstrap
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    from shiremoot_finance.conformal_gating import ConformalDecision

    _HAS_CONFORMAL = True
except ImportError:
    _HAS_CONFORMAL = False
    ConformalDecision = Any  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------- #
# Enums + exceptions                                                      #
# ---------------------------------------------------------------------- #


class VerdictOutcome(str, Enum):
    """
    Outcome of a champion-vs-challenger bootstrap comparison.

    CHAMPION_WINS   — bootstrap 95% CI of (challenger - champion) lies entirely
                      below zero; challenger is worse.
    CHALLENGER_WINS — bootstrap 95% CI lies entirely above zero; challenger
                      is better.
    INCONCLUSIVE    — CI contains zero, OR the Finding 2 parsimony cascade
                      forced the verdict regardless of CI.
    """

    CHAMPION_WINS = "CHAMPION_WINS"
    CHALLENGER_WINS = "CHALLENGER_WINS"
    INCONCLUSIVE = "INCONCLUSIVE"


class MetricName(str, Enum):
    """Metric used by BootstrapComparator."""

    F1 = "f1"
    ROC_AUC = "roc_auc"


# ---------------------------------------------------------------------- #
# PyTorchNNChallenger                                                     #
# ---------------------------------------------------------------------- #


class PyTorchNNChallenger:
    """
    Small MLP used as the SS1/23 challenger model against the
    Commit 3 stacked ensemble champion.

    Deliberately small (3 hidden layers) so it stays interpretable to the
    auditor as a "parsimonious challenger" under SS1/23 Principle 3.

    Architecture (per layer, in order):
        Linear(input_dim, hidden_dim) → BatchNorm1d → ReLU → Dropout(p)
        Linear(hidden_dim, hidden_dim) → BatchNorm1d → ReLU → Dropout(p)
        Linear(hidden_dim, hidden_dim) → BatchNorm1d → ReLU → Dropout(p)
        Linear(hidden_dim, 1)  (logit; apply sigmoid externally)

    Args:
        input_dim:  number of input features
        hidden_dim: units in each hidden layer (default 64)
        dropout:    dropout probability (default 0.20)
        seed:       RNG seed for reproducibility (default 42)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.20,
        seed: int = 42,
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError(
                "PyTorch not installed. Install with `pip install torch` to "
                "use PyTorchNNChallenger."
            )
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.seed = seed

        torch.manual_seed(seed)
        self._net = self._build_net()

    def _build_net(self) -> Any:
        """Build the 3-hidden-layer MLP."""
        layers = []
        in_dim = self.input_dim
        for _ in range(3):
            layers.extend(
                [
                    nn.Linear(in_dim, self.hidden_dim),
                    nn.BatchNorm1d(self.hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                ]
            )
            in_dim = self.hidden_dim
        layers.append(nn.Linear(self.hidden_dim, 1))
        return nn.Sequential(*layers)

    @property
    def net(self) -> Any:
        """Expose the underlying nn.Sequential for inspection + testing."""
        return self._net

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass through the MLP, returning P(y=1) via sigmoid.

        Args:
            X: feature matrix, shape (n_samples, input_dim)

        Returns:
            np.ndarray of probabilities, shape (n_samples,)
        """
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2:
            raise ValueError(
                f"X must be 2-D, got shape {X_arr.shape}"
            )
        if X_arr.shape[1] != self.input_dim:
            raise ValueError(
                f"X has {X_arr.shape[1]} features, expected {self.input_dim}"
            )
        self._net.eval()
        with torch.no_grad():
            logits = self._net(torch.from_numpy(X_arr))
            probs = torch.sigmoid(logits).squeeze(-1).numpy()
        return probs


# ---------------------------------------------------------------------- #
# ChampionChallengerVerdict dataclass                                     #
# ---------------------------------------------------------------------- #


@dataclass(frozen=True)
class ChampionChallengerVerdict:
    """
    Immutable record of a bootstrap champion-vs-challenger comparison.

    Attributes:
        outcome:                The decision — one of VerdictOutcome.
        metric:                 MetricName used (F1 or ROC_AUC).
        champion_point:         Champion metric on the held-out set.
        challenger_point:       Challenger metric on the held-out set.
        difference_point:       challenger_point - champion_point.
        ci_lower:               Lower bound of 95% bootstrap CI of the diff.
        ci_upper:               Upper bound of 95% bootstrap CI of the diff.
        n_boot:                 Bootstrap replicates run.
        seed:                   RNG seed (reproducibility).
        forced_by_parsimony:    True iff the Finding 2 cascade forced
                                 INCONCLUSIVE regardless of CI.
        extra_context:          Mapping of auxiliary audit metadata.
    """

    outcome: VerdictOutcome
    metric: MetricName
    champion_point: float
    challenger_point: float
    difference_point: float
    ci_lower: float
    ci_upper: float
    n_boot: int
    seed: int
    forced_by_parsimony: bool
    extra_context: dict = field(default_factory=dict)

    @property
    def ci_width(self) -> float:
        """Width of the bootstrap CI."""
        return self.ci_upper - self.ci_lower

    @property
    def ci_contains_zero(self) -> bool:
        """True iff the CI straddles zero (unforced inconclusive signal)."""
        return self.ci_lower <= 0.0 <= self.ci_upper


# ---------------------------------------------------------------------- #
# BootstrapComparator                                                     #
# ---------------------------------------------------------------------- #


class BootstrapComparator:
    """
    Bootstrap-CI champion-vs-challenger comparator (Commit 5 core).

    Draws n_boot bootstrap resamples of the held-out indices, computes
    (challenger_metric - champion_metric) on each resample, and reports
    the (1 - alpha) percentile CI of that difference.

    Verdict logic:
      - ci_upper   < 0  → CHAMPION_WINS
      - ci_lower   > 0  → CHALLENGER_WINS
      - otherwise       → INCONCLUSIVE

    Parsimony cascade (Finding 2 bite):
        If a ConformalDecision is supplied AND its parsimony_flag is True,
        the verdict is forced to INCONCLUSIVE regardless of CI, and
        forced_by_parsimony is set on the record.

    Args:
        n_boot:    number of bootstrap replicates (default 1000)
        alpha:     CI significance level (default 0.05 → 95% CI)
        seed:      RNG seed (default 42)
    """

    def __init__(
        self,
        n_boot: int = 1000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        if n_boot < 10:
            raise ValueError(
                f"n_boot must be at least 10 for a usable CI, got {n_boot}"
            )
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        self.n_boot = n_boot
        self.alpha = alpha
        self.seed = seed

    def compare(
        self,
        champion_scores: np.ndarray,
        challenger_scores: np.ndarray,
        y_true: np.ndarray,
        metric: MetricName | str = MetricName.F1,
        conformal_decision: Optional[Any] = None,
        threshold: float = 0.5,
        extra_context: Optional[dict] = None,
    ) -> ChampionChallengerVerdict:
        """
        Compute the bootstrap-CI verdict.

        Args:
            champion_scores:   probabilities from the champion model.
            challenger_scores: probabilities from the challenger model.
            y_true:            true binary labels in {0, 1}.
            metric:            MetricName.F1 or MetricName.ROC_AUC.
            conformal_decision: optional Commit 4 ConformalDecision.
                If present AND decision.parsimony_flag is True, the
                verdict is forced to INCONCLUSIVE (Finding 2 cascade).
            threshold:         classification threshold for F1 (ignored
                for ROC_AUC). Default 0.5.
            extra_context:     auxiliary audit metadata attached to verdict.
        """
        metric_enum = (
            metric if isinstance(metric, MetricName) else MetricName(metric)
        )

        champion = np.asarray(champion_scores, dtype=np.float64)
        challenger = np.asarray(challenger_scores, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int32)

        self._validate_inputs(champion, challenger, y, threshold)

        # Point estimates
        champion_point = self._compute_metric(
            champion, y, metric_enum, threshold
        )
        challenger_point = self._compute_metric(
            challenger, y, metric_enum, threshold
        )
        diff_point = challenger_point - champion_point

        # Bootstrap CI
        rng = np.random.default_rng(self.seed)
        n = len(y)
        diffs = np.empty(self.n_boot, dtype=np.float64)
        for i in range(self.n_boot):
            idx = rng.integers(0, n, size=n)
            try:
                champ_i = self._compute_metric(
                    champion[idx], y[idx], metric_enum, threshold
                )
                chal_i = self._compute_metric(
                    challenger[idx], y[idx], metric_enum, threshold
                )
                diffs[i] = chal_i - champ_i
            except ValueError:
                # ROC_AUC undefined on single-class bootstrap resamples;
                # F1 is defined (returns 0) but we guard anyway.
                diffs[i] = 0.0

        lo_pct = 100.0 * (self.alpha / 2.0)
        hi_pct = 100.0 * (1.0 - self.alpha / 2.0)
        ci_lower, ci_upper = np.percentile(diffs, [lo_pct, hi_pct])

        # Verdict dispatch
        forced = False
        if conformal_decision is not None and getattr(
            conformal_decision, "parsimony_flag", False
        ):
            outcome = VerdictOutcome.INCONCLUSIVE
            forced = True
        elif ci_upper < 0.0:
            outcome = VerdictOutcome.CHAMPION_WINS
        elif ci_lower > 0.0:
            outcome = VerdictOutcome.CHALLENGER_WINS
        else:
            outcome = VerdictOutcome.INCONCLUSIVE

        return ChampionChallengerVerdict(
            outcome=outcome,
            metric=metric_enum,
            champion_point=float(champion_point),
            challenger_point=float(challenger_point),
            difference_point=float(diff_point),
            ci_lower=float(ci_lower),
            ci_upper=float(ci_upper),
            n_boot=self.n_boot,
            seed=self.seed,
            forced_by_parsimony=forced,
            extra_context=dict(extra_context or {}),
        )

    # ---- Internal helpers ----

    @staticmethod
    def _validate_inputs(
        champion: np.ndarray,
        challenger: np.ndarray,
        y: np.ndarray,
        threshold: float,
    ) -> None:
        if champion.shape != challenger.shape or champion.shape != y.shape:
            raise ValueError(
                f"Shape mismatch: champion={champion.shape}, "
                f"challenger={challenger.shape}, y={y.shape}"
            )
        if champion.ndim != 1:
            raise ValueError(
                f"Inputs must be 1-D, got shape {champion.shape}"
            )
        if len(y) == 0:
            raise ValueError("Empty inputs — cannot compare")
        if not set(np.unique(y).tolist()).issubset({0, 1}):
            raise ValueError(
                f"y_true must contain only {{0, 1}}, got {np.unique(y)}"
            )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    @staticmethod
    def _compute_metric(
        scores: np.ndarray,
        y: np.ndarray,
        metric: MetricName,
        threshold: float,
    ) -> float:
        if metric is MetricName.F1:
            preds = (scores >= threshold).astype(np.int32)
            return float(f1_score(y, preds, zero_division=0))
        if metric is MetricName.ROC_AUC:
            if len(np.unique(y)) < 2:
                raise ValueError("ROC_AUC undefined on single-class input")
            return float(roc_auc_score(y, scores))
        raise ValueError(f"Unknown metric: {metric!r}")


__all__ = [
    "VerdictOutcome",
    "MetricName",
    "PyTorchNNChallenger",
    "ChampionChallengerVerdict",
    "BootstrapComparator",
]
