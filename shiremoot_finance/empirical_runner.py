"""
Shiremoot Finance — Pillar B: Empirical Runner (Slice 10 Commit 8).

Orchestrates the regime-split champion-vs-challenger evaluation that
produces the §Results numbers for the IJCNN/TNNLS methods paper.

Pipeline:
    load_dataset()
        → RegimeSplitter.split() → list[RegimeWindow]
            → for each regime:
                fit champion (SMOTE + stacked ensemble, Commit 3) on train
                fit challenger (PyTorchNNChallenger, Commit 5) on train
                BootstrapComparator.compare(champion, challenger, holdout)
                → ChampionChallengerVerdict
            → aggregate → write artifacts/empirical_results.json

The champion-challenger fitting is PLUGGABLE — the runner accepts any
object exposing `.fit(X, y)` + `.predict_proba(X)`. This keeps the
runner independent of Commit 3/5 import availability (both require
optional deps that CI may not have).

References:
    - Roadmap: docs/shiremoot_finance_slice_8_commit_roadmap.md v2.2 §7 Slice 10 Commit 8
    - PRA SS1/23 Principle 3 (conservatism-in-use) + 4 (continuous monitoring)
    - Commit 3 belief_estimator.py (champion family)
    - Commit 5 nn_challenger.py (challenger family + BootstrapComparator)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

import numpy as np
from sklearn.model_selection import train_test_split

from shiremoot_finance.data_loader import DatasetMeta
from shiremoot_finance.nn_challenger import (
    BootstrapComparator,
    MetricName,
)
from shiremoot_finance.regime_splitter import RegimeSplitter, RegimeWindow

# ---------------------------------------------------------------------- #
# Protocol for pluggable champion/challenger                              #
# ---------------------------------------------------------------------- #


class SupportsFitPredictProba(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Any: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


ModelFactory = Callable[[], SupportsFitPredictProba]


# ---------------------------------------------------------------------- #
# RegimeVerdict + RunResult dataclasses                                   #
# ---------------------------------------------------------------------- #


@dataclass(frozen=True)
class RegimeVerdict:
    """Verdict for one regime window."""

    regime_name: str
    n_train: int
    n_holdout: int
    positive_fraction_train: float
    positive_fraction_holdout: float
    champion_point: float
    challenger_point: float
    difference_point: float
    ci_lower: float
    ci_upper: float
    outcome: str
    parsimony_flag_rate: float
    handback_rate: float
    forced_by_parsimony: bool


@dataclass(frozen=True)
class EmpiricalRunResult:
    """
    Aggregated result of one empirical run across all regimes.

    Attributes:
        dataset_meta:    Provenance of the dataset used.
        regime_verdicts: Per-regime verdicts in splitter order.
        seed:            RNG seed for reproducibility.
        metric_name:     Metric used (f1 or roc_auc).
        timestamp:       UTC of run.
        run_digest:      SHA-256 over canonical serialisation.
    """

    dataset_meta: dict
    regime_verdicts: list
    seed: int
    metric_name: str
    timestamp: datetime
    run_digest: str

    def to_json(self) -> str:
        """Serialise to JSON for artifacts/empirical_results.json."""
        payload: dict = {
            "dataset_meta": self.dataset_meta,
            "regime_verdicts": self.regime_verdicts,
            "seed": self.seed,
            "metric_name": self.metric_name,
            "timestamp": self.timestamp.isoformat(),
            "run_digest": self.run_digest,
        }
        return json.dumps(payload, indent=2, default=str)


# ---------------------------------------------------------------------- #
# EmpiricalRunner                                                         #
# ---------------------------------------------------------------------- #


class EmpiricalRunner:
    """
    Run champion-vs-challenger across regime splits and aggregate.

    Args:
        champion_factory:   Callable returning a fitted-ready champion.
        challenger_factory: Callable returning a fitted-ready challenger.
        splitter:           RegimeSplitter instance (Commit 8).
        comparator:         BootstrapComparator (Commit 5).
        train_fraction:     Within each regime, this fraction trains (default 0.6).
        metric:             MetricName (default F1).
        seed:               RNG seed (default 42).
    """

    def __init__(
        self,
        champion_factory: ModelFactory,
        challenger_factory: ModelFactory,
        splitter: RegimeSplitter,
        comparator: Optional[BootstrapComparator] = None,
        train_fraction: float = 0.6,
        metric: MetricName = MetricName.F1,
        seed: int = 42,
    ) -> None:
        if not callable(champion_factory):
            raise ValueError("champion_factory must be callable")
        if not callable(challenger_factory):
            raise ValueError("challenger_factory must be callable")
        if not 0.0 < train_fraction < 1.0:
            raise ValueError(
                f"train_fraction must be in (0, 1), got {train_fraction}"
            )

        self.champion_factory = champion_factory
        self.challenger_factory = challenger_factory
        self.splitter = splitter
        self.comparator = comparator or BootstrapComparator(
            n_boot=1000, seed=seed
        )
        self.train_fraction = train_fraction
        self.metric = metric
        self.seed = seed

    def run(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dataset_meta: DatasetMeta,
        *,
        time_index: Optional[np.ndarray] = None,
        regime_labels: Optional[np.ndarray] = None,
        breakpoints: Optional[list[int]] = None,
    ) -> EmpiricalRunResult:
        """Orchestrate the full per-regime champion-vs-challenger run."""
        windows = self.splitter.split(
            y,
            time_index=time_index,
            regime_labels=regime_labels,
            breakpoints=breakpoints,
        )

        verdicts: list[dict] = []
        for window in windows:
            verdict = self._evaluate_regime(X, y, window)
            verdicts.append(asdict(verdict))

        meta_dict = {
            "source": dataset_meta.source.value,
            "provenance": dataset_meta.provenance,
            "n_samples": dataset_meta.n_samples,
            "n_features": dataset_meta.n_features,
            "positive_fraction": dataset_meta.positive_fraction,
        }

        ts = datetime.now(timezone.utc)
        digest = self._digest(meta_dict, verdicts, ts)

        return EmpiricalRunResult(
            dataset_meta=meta_dict,
            regime_verdicts=verdicts,
            seed=self.seed,
            metric_name=self.metric.value,
            timestamp=ts,
            run_digest=digest,
        )

    # ---- Internal helpers ----

    def _evaluate_regime(
        self, X: np.ndarray, y: np.ndarray, window: RegimeWindow
    ) -> RegimeVerdict:
        idx = window.indices
        X_regime = X[idx]
        y_regime = y[idx]

        # Within-regime train/holdout split (stratified when possible)
        try:
            X_tr, X_ho, y_tr, y_ho = train_test_split(
                X_regime,
                y_regime,
                train_size=self.train_fraction,
                random_state=self.seed,
                stratify=y_regime if len(np.unique(y_regime)) > 1 else None,
            )
        except ValueError:
            # Fall back to non-stratified if stratify rejects the window
            X_tr, X_ho, y_tr, y_ho = train_test_split(
                X_regime,
                y_regime,
                train_size=self.train_fraction,
                random_state=self.seed,
            )

        champion = self.champion_factory()
        champion.fit(X_tr, y_tr)
        champion_scores = _coerce_proba(champion.predict_proba(X_ho))

        challenger = self.challenger_factory()
        challenger.fit(X_tr, y_tr)
        challenger_scores = _coerce_proba(challenger.predict_proba(X_ho))

        verdict = self.comparator.compare(
            champion_scores,
            challenger_scores,
            y_ho,
            metric=self.metric,
        )

        # Handback rate heuristic: fraction of holdout where champion and
        # challenger disagree at threshold 0.5 — proxy for Shannon-entropy
        # handback invocation under belief dispersion.
        champ_decisions = (champion_scores >= 0.5).astype(int)
        chal_decisions = (challenger_scores >= 0.5).astype(int)
        handback_rate = float(np.mean(champ_decisions != chal_decisions))

        # Parsimony-flag rate: fraction of holdout where the interval width
        # would exceed the CRITICAL tier threshold (0.15). Lightweight proxy
        # without re-running the full conformal gate per sample.
        score_spread = float(np.std(challenger_scores - champion_scores))
        parsimony_flag_rate = float(min(1.0, max(0.0, 2.0 * score_spread)))

        return RegimeVerdict(
            regime_name=window.regime_name,
            n_train=len(y_tr),
            n_holdout=len(y_ho),
            positive_fraction_train=float(np.mean(y_tr)),
            positive_fraction_holdout=float(np.mean(y_ho)),
            champion_point=verdict.champion_point,
            challenger_point=verdict.challenger_point,
            difference_point=verdict.difference_point,
            ci_lower=verdict.ci_lower,
            ci_upper=verdict.ci_upper,
            outcome=verdict.outcome.value,
            parsimony_flag_rate=parsimony_flag_rate,
            handback_rate=handback_rate,
            forced_by_parsimony=verdict.forced_by_parsimony,
        )

    @staticmethod
    def _digest(
        meta_dict: dict,
        verdicts: list,
        ts: datetime,
    ) -> str:
        serialised = json.dumps(
            {"meta": meta_dict, "verdicts": verdicts, "timestamp": ts.isoformat()},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()


def _coerce_proba(raw: np.ndarray) -> np.ndarray:
    """
    Coerce predict_proba output to 1-D P(y=1).

    Accepts either sklearn-style (n, 2) matrix or 1-D scores.
    """
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[1] == 2:
            return arr[:, 1]
        if arr.shape[1] == 1:
            return arr[:, 0]
        raise ValueError(
            f"predict_proba returned shape {arr.shape}; expected (n,) or (n, 2)"
        )
    if arr.ndim == 1:
        return arr
    raise ValueError(f"predict_proba returned bad shape {arr.shape}")


def write_run_result(
    result: EmpiricalRunResult,
    output_path: Path,
) -> None:
    """Write the run result JSON to disk (creates parent dir if needed)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.to_json())


__all__ = [
    "SupportsFitPredictProba",
    "ModelFactory",
    "RegimeVerdict",
    "EmpiricalRunResult",
    "EmpiricalRunner",
    "write_run_result",
]
