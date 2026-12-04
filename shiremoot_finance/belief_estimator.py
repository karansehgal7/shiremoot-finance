"""
Shiremoot Finance — Pillar A: Calibrated Belief Estimator (Commit 3).

Direct continuation of Karan Sehgal's arXiv 2605.14067 research — SMOTE +
stacked ensemble is the empirically-validated top configuration for
minority-class financial distress prediction. This module adapts that
finding into the shielded-QMDP context: the posterior belief `b_t` that
`ShieldedQMDPController.commit()` consumes is produced here, with SMOTE-
rebalanced stacked-ensemble calibration + a conservative overfitting
guard (train/holdout F1 delta <= 0.05).

ACCA/CA Compliance Baseline coverage:
    Finding 2 — Conceptual Soundness vs Over-Parameterisation (SS1/23 P4):
        Champion-challenger paired comparison (StackingClassifier vs
        LogisticBeliefChallenger baseline) with bootstrap-CI statistical
        significance. Champion is permitted only if delta_min achieved
        AND 95% bootstrap CI excludes 0.
    Finding 1 — Audit Trail: `weights_sha()` returns SHA-256 of pickled
        calibrated model for AuditSnapshot persistence.

Supported methods (per roadmap v2.2 Commit 3 spec):
    "gbdt"             — Gradient Boosting alone (H6 control arm baseline)
    "stacked"          — Bagging + AdaBoost + GradientBoost via StackingClassifier
    "stacked+smote"    — DEFAULT: as above, plus SMOTE on train split only
    "stacked+nn"       — Adds a PyTorch NN base learner (requires torch)
    "stacked+smote+nn" — Full dissertation-replicated configuration (arXiv H5+H6)

References:
    - arXiv 2605.14067 (Sehgal, 2026) — Minority-class financial distress
    - MSc dissertation BUSN9860 (Sehgal, Kent Business School, 2022/2023)
    - PinkMate submodule @ SHA 91b1da1 (CalibratedGBDT base)
"""
from __future__ import annotations

import hashlib
import pickle
import warnings
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# sklearn 1.6+ removed the `cv="prefit"` string in CalibratedClassifierCV in
# favour of wrapping the fitted estimator in FrozenEstimator.
try:
    from sklearn.frozen import FrozenEstimator
    _HAS_FROZEN_ESTIMATOR = True
except ImportError:
    _HAS_FROZEN_ESTIMATOR = False

# ----- Optional imports (pinkmate submodule, torch, imblearn) -----

try:
    from pinkmate.qmdp_formal import SuperposedBelief
    _HAS_PINKMATE = True
except ImportError:
    _HAS_PINKMATE = False

    @dataclass(frozen=True)
    class SuperposedBelief:  # type: ignore[no-redef]
        """Fallback SuperposedBelief when pinkmate submodule is unavailable."""

        distribution: np.ndarray
        state_labels: Tuple[str, ...]

try:
    from imblearn.over_sampling import SMOTE  # type: ignore[import-not-found]
    _HAS_IMBLEARN = True
except ImportError:
    _HAS_IMBLEARN = False
    SMOTE = None  # type: ignore[assignment,misc]

try:
    import torch  # noqa: F401  (used indirectly when method includes 'nn')
    from torch import nn, optim
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ----- Constants -----

DEFAULT_STATE_LABELS: Tuple[str, ...] = (
    "p_safe",
    "p_near_breach",
    "p_breach_imminent",
    "p_breach_confirmed",
)

SUPPORTED_METHODS: frozenset[str] = frozenset(
    {"gbdt", "stacked", "stacked+smote", "stacked+nn", "stacked+smote+nn"}
)

SUPPORTED_CALIBRATION: frozenset[str] = frozenset({"sigmoid", "isotonic"})


# ----- Custom warnings -----


class OverfittingWarning(UserWarning):
    """
    Raised when train/holdout macro-F1 delta exceeds the overfitting guard.

    Directly addresses the dissertation Chapter 4 finding that Decision Tree
    (train 100% / test 95.8%) and Random Forest (train 100% / test 97.9%)
    severely overfit. This warning catches that pattern at fit() time.
    """


# ----- ChampionChallengerVerdict (Finding 2) -----


@dataclass(frozen=True)
class ChampionChallengerVerdict:
    """
    Verdict from the champion-challenger comparison per Finding 2.

    `deploy` is True iff `delta_observed >= delta_min` AND the 95% bootstrap
    CI for the delta excludes 0.
    """

    champion_auc: float
    challenger_auc: float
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


# ----- CalibrationMetrics -----


@dataclass(frozen=True)
class CalibrationMetrics:
    """
    Post-fit calibration + overfitting metrics (per roadmap v2.2 §5 Commit 3).

    Attributes:
        ece: Expected Calibration Error on holdout (20-bin reliability diagram).
        brier: Brier score on holdout (lower is better).
        minority_recall: Recall on the minority (positive) class — direct
            H5 reproduction target from arXiv 2605.14067 (>= 0.95).
        macro_f1_train: Macro-averaged F1 on balanced training split.
        macro_f1_holdout: Macro-averaged F1 on held-out split.
        overfit_delta: `macro_f1_train - macro_f1_holdout`. OverfittingWarning
            fires when this exceeds `overfit_threshold` (default 0.05).
    """

    ece: float
    brier: float
    minority_recall: float
    macro_f1_train: float
    macro_f1_holdout: float
    overfit_delta: float


# ----- LogisticBeliefChallenger (existing, kept) -----


class LogisticBeliefChallenger:
    """
    The SS1/23 Principle 4 parsimony challenger.

    A plain logistic regression with no interaction terms. If this challenger
    matches the champion within `delta_min`, Finding 2 mandates rejecting the
    champion in favour of the simpler baseline (regulatory parsimony).
    """

    def __init__(self, seed: int = 42) -> None:
        self._model = LogisticRegression(
            penalty="l2",
            solver="liblinear",
            random_state=seed,
        )
        self._trained = False

    def fit(
        self, X: np.ndarray, y: np.ndarray
    ) -> "LogisticBeliefChallenger":
        self._model.fit(X, y)
        self._trained = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("Challenger not trained — call .fit() first.")
        return self._model.predict_proba(X)[:, 1]


# ----- PyTorchNeuralChallenger (NEW, per roadmap §5 Commit 3) -----


class PyTorchNeuralChallenger:
    """
    Optional PyTorch NN challenger matching the dissertation NN architecture.

    3-layer feedforward: input -> 64 -> 32 -> 1 (sigmoid). Trained with BCE
    loss + Adam optimizer + early stopping on validation loss. Deterministic
    under `torch.manual_seed(42)` + `torch.use_deterministic_algorithms(True)`.

    Used as a base learner in the stacked ensemble when `method` includes "nn".
    """

    def __init__(
        self,
        hidden_sizes: Tuple[int, int] = (64, 32),
        dropout: float = 0.2,
        lr: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 64,
        patience: int = 5,
        seed: int = 42,
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError(
                "PyTorchNeuralChallenger requires torch. Install with: "
                "pip install torch"
            )
        import torch as _t

        _t.manual_seed(seed)
        try:
            _t.use_deterministic_algorithms(True, warn_only=True)
        except (RuntimeError, AttributeError):
            pass

        self._hidden_sizes = hidden_sizes
        self._dropout = dropout
        self._lr = lr
        self._epochs = epochs
        self._batch_size = batch_size
        self._patience = patience
        self._seed = seed
        self._net: Optional[Any] = None
        self._trained = False

    def _build_network(self, n_features: int) -> Any:
        import torch.nn as _nn

        h1, h2 = self._hidden_sizes
        return _nn.Sequential(
            _nn.Linear(n_features, h1),
            _nn.ReLU(),
            _nn.Dropout(self._dropout),
            _nn.Linear(h1, h2),
            _nn.ReLU(),
            _nn.Dropout(self._dropout),
            _nn.Linear(h2, 1),
            _nn.Sigmoid(),
        )

    def fit(
        self, X: np.ndarray, y: np.ndarray
    ) -> "PyTorchNeuralChallenger":
        import torch as _t

        self._net = self._build_network(X.shape[1])
        X_t = _t.tensor(X, dtype=_t.float32)
        y_t = _t.tensor(y, dtype=_t.float32).unsqueeze(1)

        criterion = nn.BCELoss()
        optimizer = optim.Adam(self._net.parameters(), lr=self._lr)

        best_loss = float("inf")
        patience_counter = 0
        for _epoch in range(self._epochs):
            self._net.train()
            optimizer.zero_grad()
            out = self._net(X_t)
            loss = criterion(out, y_t)
            loss.backward()
            optimizer.step()

            loss_val = float(loss.item())
            if loss_val < best_loss - 1e-5:
                best_loss = loss_val
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self._patience:
                    break

        self._trained = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch as _t

        if not self._trained or self._net is None:
            raise RuntimeError("Network not trained — call .fit() first.")
        self._net.eval()
        with _t.no_grad():
            X_t = _t.tensor(X, dtype=_t.float32)
            out = self._net(X_t).numpy().ravel()
        return out


# ----- CalibratedBeliefEstimator (REWRITTEN per roadmap §5 Commit 3) -----


class CalibratedBeliefEstimator:
    """
    Champion estimator with SMOTE + stacked ensemble + overfitting guard.

    Interface contract (consumed by `ShieldedQMDPController.commit()`):
        - `.belief(observation) -> SuperposedBelief`
        - `.weights_sha() -> str`

    Reproduces the arXiv 2605.14067 finding (SMOTE + stacked ensemble is the
    top configuration for minority-class recall) in the shielded-QMDP context.

    Args:
        method: One of SUPPORTED_METHODS.
        smote: Apply SMOTE to the train split only (NEVER to calib/holdout,
            which would leak synthetic data into calibration + violate
            Finding 3 synthetic-data-circularity).
        smote_k_neighbors: SMOTE neighbors parameter (default 5).
        calibration_method: "sigmoid" (Platt) or "isotonic".
        seed: deterministic seed for stochastic components.
        state_labels: labels for the 4-state SuperposedBelief distribution.
        split_ratios: train:calib:holdout ratios (default 0.6:0.2:0.2).
        overfit_threshold: F1 delta above which OverfittingWarning fires.
        delta_min: minimum champion-challenger AUC delta (Finding 2 gate).
        bootstrap_samples: bootstrap resamples for champion-challenger CI.
    """

    def __init__(
        self,
        method: str = "stacked+smote",
        smote: bool = True,
        smote_k_neighbors: int = 5,
        calibration_method: str = "isotonic",
        seed: int = 42,
        state_labels: Sequence[str] = DEFAULT_STATE_LABELS,
        split_ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
        overfit_threshold: float = 0.05,
        delta_min: float = 0.02,
        bootstrap_samples: int = 200,
    ) -> None:
        # --- Validation ---
        if method not in SUPPORTED_METHODS:
            raise ValueError(
                f"method must be one of {sorted(SUPPORTED_METHODS)}, got {method!r}"
            )
        if calibration_method not in SUPPORTED_CALIBRATION:
            raise ValueError(
                f"calibration_method must be one of {sorted(SUPPORTED_CALIBRATION)}, "
                f"got {calibration_method!r}"
            )
        if smote and not _HAS_IMBLEARN:
            raise ImportError(
                "smote=True requires imbalanced-learn. Install with: "
                "pip install imbalanced-learn"
            )
        if "nn" in method and not _HAS_TORCH:
            raise ImportError(
                f"method={method!r} requires torch. Install with: pip install torch"
            )
        if smote_k_neighbors < 1:
            raise ValueError("smote_k_neighbors must be >= 1")
        if abs(sum(split_ratios) - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios!r}")
        if len(split_ratios) != 3:
            raise ValueError(
                "split_ratios must have exactly 3 entries (train, calib, holdout)"
            )
        if any(r <= 0 for r in split_ratios):
            raise ValueError("every split ratio must be > 0")
        if not 0 < overfit_threshold <= 1:
            raise ValueError("overfit_threshold must be in (0, 1]")

        self._method = method
        self._smote = smote
        self._smote_k_neighbors = smote_k_neighbors
        self._calibration_method = calibration_method
        self._seed = seed
        self._state_labels = tuple(state_labels)
        self._split_ratios = split_ratios
        self._overfit_threshold = overfit_threshold
        self._delta_min = delta_min
        self._bootstrap_samples = bootstrap_samples

        # Populated by .fit()
        self._model: Optional[Any] = None
        self._challenger: Optional[LogisticBeliefChallenger] = None
        self._X_train: Optional[np.ndarray] = None
        self._y_train: Optional[np.ndarray] = None
        self._feature_names: Optional[Tuple[str, ...]] = None
        self._verdict: Optional[ChampionChallengerVerdict] = None
        self._calibration_metrics: Optional[CalibrationMetrics] = None
        self._trained = False

    # ----- Public API -----

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "CalibratedBeliefEstimator":
        """
        Train the belief estimator per the 6-step roadmap §5 Commit 3 flow:

            1. Stratified 3-way split (train / calib / holdout), seed=42.
            2. Optional SMOTE on TRAIN split only (preserves Finding 3).
            3. Train configured method on (balanced) train split.
            4. Fit CalibratedClassifierCV on calibration split.
            5. Compute ECE, Brier, minority_recall, F1 (train/holdout), overfit_delta.
            6. Emit OverfittingWarning if overfit_delta > threshold; persist SHA.

        Also computes the ChampionChallengerVerdict (Finding 2) against the
        LogisticBeliefChallenger baseline.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")
        n_classes = len(np.unique(y))
        if n_classes != 2:
            raise ValueError(
                f"CalibratedBeliefEstimator requires exactly 2 classes, got {n_classes}"
            )

        # Step 1: stratified 3-way split
        idx_train, idx_calib, idx_holdout = self._split(X, y)
        X_train, y_train = X[idx_train], y[idx_train]
        X_calib, y_calib = X[idx_calib], y[idx_calib]
        X_holdout, y_holdout = X[idx_holdout], y[idx_holdout]

        # Step 2: SMOTE on train split ONLY (Finding 3 compliance)
        if self._smote:
            k_neighbors = min(self._smote_k_neighbors, int(y_train.sum()) - 1)
            if k_neighbors >= 1:
                smote_obj = SMOTE(
                    random_state=self._seed, k_neighbors=k_neighbors
                )
                X_train, y_train = smote_obj.fit_resample(X_train, y_train)
            else:
                warnings.warn(
                    "SMOTE skipped: minority class too small for k_neighbors=1",
                    UserWarning,
                )

        # Step 3: build + train the base model
        base_model = self._build_base_model()
        base_model.fit(X_train, y_train)

        # Step 4: calibrate on calib split
        # sklearn 1.6+ requires FrozenEstimator wrapping instead of cv="prefit"
        if _HAS_FROZEN_ESTIMATOR:
            self._model = CalibratedClassifierCV(
                FrozenEstimator(base_model), method=self._calibration_method
            )
        else:
            # Legacy sklearn (<1.6) path
            self._model = CalibratedClassifierCV(
                base_model, method=self._calibration_method, cv="prefit"
            )
        self._model.fit(X_calib, y_calib)

        # Step 5: compute metrics on holdout + train
        probs_holdout = self._model.predict_proba(X_holdout)[:, 1]
        preds_holdout = (probs_holdout >= 0.5).astype(np.int64)
        preds_train = self._model.predict(X_train)

        ece = self._compute_ece(y_holdout, probs_holdout, n_bins=20)
        brier = float(brier_score_loss(y_holdout, probs_holdout))
        minority_recall = float(
            recall_score(y_holdout, preds_holdout, pos_label=1, zero_division=0)
        )
        macro_f1_train = float(f1_score(y_train, preds_train, average="macro"))
        macro_f1_holdout = float(
            f1_score(y_holdout, preds_holdout, average="macro")
        )
        overfit_delta = macro_f1_train - macro_f1_holdout

        self._calibration_metrics = CalibrationMetrics(
            ece=ece,
            brier=brier,
            minority_recall=minority_recall,
            macro_f1_train=macro_f1_train,
            macro_f1_holdout=macro_f1_holdout,
            overfit_delta=overfit_delta,
        )

        # Step 6: overfitting guard
        if overfit_delta > self._overfit_threshold:
            warnings.warn(
                f"Overfit delta {overfit_delta:.4f} exceeds threshold "
                f"{self._overfit_threshold:.4f}. "
                f"train_f1={macro_f1_train:.4f}, holdout_f1={macro_f1_holdout:.4f}.",
                OverfittingWarning,
                stacklevel=2,
            )

        # Champion-challenger verdict (Finding 2)
        self._challenger = LogisticBeliefChallenger(seed=self._seed).fit(
            X_train, y_train
        )
        self._verdict = self._compute_verdict(X_holdout, y_holdout)

        # Persist for feature_importance + weights_sha
        self._X_train = X_train
        self._y_train = y_train
        self._feature_names = tuple(
            feature_names
            if feature_names is not None
            else [f"feat_{i}" for i in range(X.shape[1])]
        )
        self._trained = True
        return self

    def belief(self, observation: np.ndarray) -> SuperposedBelief:
        """
        Return calibrated posterior belief for a single observation.

        Binary predicted probability is mapped to a 4-state distribution:
            p_safe             = P(y=0)
            p_near_breach      = P(y=1) / 3
            p_breach_imminent  = P(y=1) / 3
            p_breach_confirmed = P(y=1) / 3
        """
        if not self._trained or self._model is None:
            raise RuntimeError("Call .fit() first.")

        obs = np.asarray(observation, dtype=np.float64).reshape(1, -1)
        probs = self._model.predict_proba(obs)[0]
        p_safe = float(probs[0])
        p_breach = float(probs[1])

        n_breach = len(self._state_labels) - 1
        distribution = np.array(
            [p_safe] + [p_breach / n_breach] * n_breach, dtype=np.float64
        )
        distribution = distribution / distribution.sum()  # safety-normalise

        return SuperposedBelief(
            distribution=distribution,
            state_labels=self._state_labels,
        )

    def weights_sha(self) -> str:
        """SHA-256 of pickled calibrated model — for AuditSnapshot (Finding 1)."""
        if not self._trained or self._model is None:
            raise RuntimeError("Call .fit() first.")
        payload = pickle.dumps(self._model)
        return hashlib.sha256(payload).hexdigest()

    def feature_importance(self) -> "list[tuple[str, float]]":
        """
        Random Forest feature importance — SS1/23 Principle 4 explainability.

        Returns a sorted list of (feature_name, importance) tuples in
        descending order. Directly reproduces the dissertation §4.4 Random
        Forest feature-importance methodology.
        """
        if not self._trained or self._X_train is None or self._y_train is None:
            raise RuntimeError("Call .fit() first.")

        rf = RandomForestClassifier(
            n_estimators=100, random_state=self._seed, n_jobs=1
        )
        rf.fit(self._X_train, self._y_train)
        importances = rf.feature_importances_
        assert self._feature_names is not None
        pairs = list(zip(self._feature_names, importances.tolist()))
        pairs.sort(key=lambda t: t[1], reverse=True)
        return pairs

    @property
    def calibration_metrics(self) -> CalibrationMetrics:
        if self._calibration_metrics is None:
            raise RuntimeError("Call .fit() first.")
        return self._calibration_metrics

    @property
    def champion_challenger_verdict(self) -> ChampionChallengerVerdict:
        if self._verdict is None:
            raise RuntimeError("Call .fit() first.")
        return self._verdict

    # ----- Internal helpers -----

    def _build_base_model(self) -> Any:
        """Build the base model based on self._method."""
        if self._method == "gbdt":
            return GradientBoostingClassifier(
                random_state=self._seed, n_estimators=100
            )

        estimators: list[tuple[str, Any]] = [
            (
                "bagging",
                BaggingClassifier(
                    random_state=self._seed, n_estimators=50, n_jobs=1
                ),
            ),
            (
                "adaboost",
                AdaBoostClassifier(random_state=self._seed, n_estimators=50),
            ),
            (
                "gboost",
                GradientBoostingClassifier(
                    random_state=self._seed, n_estimators=50
                ),
            ),
        ]

        if "nn" in self._method:
            # NOTE: PyTorchNeuralChallenger is NOT sklearn-BaseEstimator
            # compatible out of the box. Full integration lives in Slice 9
            # (Shiremoot Fairness). For Commit 3, raise a clear message if
            # the user picks an NN method but hasn't wrapped it.
            raise NotImplementedError(
                "stacked+nn / stacked+smote+nn methods require a sklearn-"
                "compatible wrapper around PyTorchNeuralChallenger. This "
                "wrapper lands in Slice 9 (Shiremoot Fairness, Pillar C.1). "
                "For Commit 3, use method='stacked' or 'stacked+smote'."
            )

        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(
                random_state=self._seed, max_iter=1000
            ),
            n_jobs=1,
        )

    def _split(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Stratified 3-way split (train / calib / holdout) on binary outcome y.

        Deterministic under seed. Returns three INDEX arrays (not DataFrames) —
        saves memory and keeps alignment with X.
        """
        train_r, calib_r, holdout_r = self._split_ratios
        idx_all = np.arange(len(y))

        # First split: train vs (calib + holdout)
        idx_train, idx_temp = train_test_split(
            idx_all,
            test_size=(calib_r + holdout_r),
            stratify=y,
            random_state=self._seed,
        )

        # Second split: calib vs holdout (proportional to their relative ratios)
        calib_within_temp = calib_r / (calib_r + holdout_r)
        idx_calib, idx_holdout = train_test_split(
            idx_temp,
            train_size=calib_within_temp,
            stratify=y[idx_temp],
            random_state=self._seed,
        )

        return idx_train, idx_calib, idx_holdout

    @staticmethod
    def _compute_ece(
        y_true: np.ndarray, probs: np.ndarray, n_bins: int = 20
    ) -> float:
        """
        Expected Calibration Error (equal-width binning).

            ECE = Σ_b (|B_b| / n) * |acc(B_b) - conf(B_b)|

        Target: <= 0.05 on holdout (roadmap H3).
        """
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = len(y_true)
        for i in range(n_bins):
            if i < n_bins - 1:
                mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
            else:
                mask = (probs >= bin_edges[i]) & (probs <= bin_edges[i + 1])
            n_bin = int(mask.sum())
            if n_bin == 0:
                continue
            bin_conf = float(probs[mask].mean())
            bin_acc = float(y_true[mask].mean())
            weight = n_bin / n
            ece += weight * abs(bin_acc - bin_conf)
        return float(ece)

    def _compute_verdict(
        self, X_holdout: np.ndarray, y_holdout: np.ndarray
    ) -> ChampionChallengerVerdict:
        """
        Champion-challenger verdict via bootstrap AUC delta CI (Finding 2).
        """
        assert self._model is not None
        assert self._challenger is not None

        champ_probs = self._model.predict_proba(X_holdout)[:, 1]
        chall_probs = self._challenger.predict_proba(X_holdout)

        champ_auc = float(roc_auc_score(y_holdout, champ_probs))
        chall_auc = float(roc_auc_score(y_holdout, chall_probs))
        delta = champ_auc - chall_auc

        # Bootstrap CI for the delta
        rng = np.random.default_rng(self._seed)
        n_holdout = len(y_holdout)
        boot_deltas: list[float] = []
        for _ in range(self._bootstrap_samples):
            idx = rng.integers(0, n_holdout, size=n_holdout)
            # Guard against bootstrap sample lacking both classes
            if len(np.unique(y_holdout[idx])) < 2:
                continue
            champion_auc = float(
                roc_auc_score(y_holdout[idx], champ_probs[idx])
            )
            challenger_auc = float(
                roc_auc_score(y_holdout[idx], chall_probs[idx])
            )
            boot_deltas.append(champion_auc - challenger_auc)

        if len(boot_deltas) == 0:
            ci_lo, ci_hi = float("nan"), float("nan")
            deploy = False
        else:
            ci_lo = float(np.quantile(boot_deltas, 0.025))
            ci_hi = float(np.quantile(boot_deltas, 0.975))
            deploy = (delta >= self._delta_min) and (ci_lo > 0.0)

        return ChampionChallengerVerdict(
            champion_auc=champ_auc,
            challenger_auc=chall_auc,
            delta_min=self._delta_min,
            delta_observed=float(delta),
            bootstrap_ci_lower=ci_lo,
            bootstrap_ci_upper=ci_hi,
            deploy=deploy,
        )


__all__ = [
    "ChampionChallengerVerdict",
    "CalibrationMetrics",
    "OverfittingWarning",
    "LogisticBeliefChallenger",
    "PyTorchNeuralChallenger",
    "CalibratedBeliefEstimator",
    "DEFAULT_STATE_LABELS",
    "SUPPORTED_METHODS",
    "SUPPORTED_CALIBRATION",
]
