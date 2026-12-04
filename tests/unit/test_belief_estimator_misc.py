"""
Unit tests for `CalibratedBeliefEstimator`:
    - Feature importance (Random Forest, SS1/23 Principle 4)
    - Champion-challenger verdict (Finding 2, bootstrap CI)
    - Logistic + PyTorch challengers (standalone)
    - ECE closed-form sanity
"""
from __future__ import annotations

import numpy as np
import pytest

from shiremoot_finance.belief_estimator import (
    CalibratedBeliefEstimator,
    ChampionChallengerVerdict,
    LogisticBeliefChallenger,
)


def _make_signal_binary(n: int = 400, n_features: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features))
    w = np.array([0.9, 0.7, 0.5] + [0.0] * (n_features - 3))
    linear = X @ w + rng.standard_normal(n) * 0.5
    threshold = np.quantile(linear, 0.80)
    y = (linear >= threshold).astype(np.int64)
    return X, y


class TestFeatureImportance:
    """Random Forest feature importance per dissertation §4.4."""

    def test_feature_importance_returns_sorted_descending(self) -> None:
        X, y = _make_signal_binary()
        est = CalibratedBeliefEstimator(method="gbdt", smote=False)
        est.fit(X, y)
        importances = est.feature_importance()
        # Sorted descending by importance
        for a, b in zip(importances, importances[1:]):
            assert a[1] >= b[1]

    def test_feature_importance_signal_features_rank_high(self) -> None:
        """First 3 features carry signal (w=[0.9, 0.7, 0.5]); rest are noise."""
        X, y = _make_signal_binary(n=600)
        est = CalibratedBeliefEstimator(method="gbdt", smote=False)
        est.fit(X, y)
        importances = est.feature_importance()
        # At least ONE of the top-3-reported features should be a signal feature
        top_3_names = [name for name, _ in importances[:3]]
        signal_features = {"feat_0", "feat_1", "feat_2"}
        assert any(n in signal_features for n in top_3_names)

    def test_feature_importance_custom_feature_names_respected(self) -> None:
        X, y = _make_signal_binary(n=400, n_features=5)
        est = CalibratedBeliefEstimator(method="gbdt", smote=False)
        custom_names = ["roa", "debt_ratio", "ebitda", "cash_flow", "net_income"]
        est.fit(X, y, feature_names=custom_names)
        importances = est.feature_importance()
        reported_names = {name for name, _ in importances}
        assert reported_names == set(custom_names)

    def test_feature_importance_before_fit_raises(self) -> None:
        est = CalibratedBeliefEstimator(method="gbdt", smote=False)
        with pytest.raises(RuntimeError, match="Call .fit"):
            est.feature_importance()


class TestChampionChallengerVerdict:
    """Finding 2: champion-challenger comparison with bootstrap CI."""

    def test_verdict_is_populated_after_fit(self) -> None:
        X, y = _make_signal_binary(n=500)
        est = CalibratedBeliefEstimator(method="stacked", smote=False)
        est.fit(X, y)
        v = est.champion_challenger_verdict
        assert isinstance(v, ChampionChallengerVerdict)
        assert 0.0 <= v.champion_auc <= 1.0
        assert 0.0 <= v.challenger_auc <= 1.0

    def test_verdict_consistency_check(self) -> None:
        """
        Verdict.deploy must match the logical AND of
        (delta_observed >= delta_min) AND (bootstrap_ci_lower > 0).
        Constructor __post_init__ enforces this.
        """
        # Should NOT raise
        v = ChampionChallengerVerdict(
            champion_auc=0.80,
            challenger_auc=0.76,
            delta_min=0.02,
            delta_observed=0.04,
            bootstrap_ci_lower=0.01,
            bootstrap_ci_upper=0.07,
            deploy=True,
        )
        assert v.deploy is True

    def test_verdict_inconsistency_raises(self) -> None:
        """deploy=True contradicts bootstrap_ci_lower=-0.01 → ValueError."""
        with pytest.raises(ValueError, match="Verdict inconsistency"):
            ChampionChallengerVerdict(
                champion_auc=0.80,
                challenger_auc=0.76,
                delta_min=0.02,
                delta_observed=0.04,
                bootstrap_ci_lower=-0.01,  # CI crosses zero
                bootstrap_ci_upper=0.07,
                deploy=True,  # claims deploy but CI invalid
            )

    def test_verdict_before_fit_raises(self) -> None:
        est = CalibratedBeliefEstimator(method="gbdt", smote=False)
        with pytest.raises(RuntimeError, match="Call .fit"):
            _ = est.champion_challenger_verdict


class TestLogisticBeliefChallenger:
    """Standalone unit tests for the Finding 2 parsimony challenger."""

    def test_predict_before_fit_raises(self) -> None:
        ch = LogisticBeliefChallenger(seed=42)
        with pytest.raises(RuntimeError, match="not trained"):
            ch.predict_proba(np.zeros((10, 5)))

    def test_fit_and_predict_shapes(self) -> None:
        X, y = _make_signal_binary(n=200, n_features=5)
        ch = LogisticBeliefChallenger(seed=42).fit(X, y)
        probs = ch.predict_proba(X)
        assert probs.shape == (200,)
        assert np.all(probs >= 0) and np.all(probs <= 1)

    def test_deterministic_under_seed(self) -> None:
        X, y = _make_signal_binary(n=200, n_features=5)
        a = LogisticBeliefChallenger(seed=42).fit(X, y).predict_proba(X)
        b = LogisticBeliefChallenger(seed=42).fit(X, y).predict_proba(X)
        np.testing.assert_array_almost_equal(a, b)


class TestECEClosedForm:
    """Closed-form ECE sanity tests."""

    def test_perfect_calibration_zero_ece(self) -> None:
        """
        If predicted probability == empirical frequency in every bin, ECE = 0.
        """
        y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])  # 30% positive
        probs = np.full(10, 0.3)
        ece = CalibratedBeliefEstimator._compute_ece(y_true, probs, n_bins=20)
        # All 10 samples land in bin containing 0.3; conf=0.3, acc=0.3 → ECE=0
        assert ece < 0.05

    def test_maximal_miscalibration_high_ece(self) -> None:
        """
        If model predicts 0.9 but true frequency is 0.1, ECE should be ≈0.8.
        """
        y_true = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # 10% positive
        probs = np.full(10, 0.9)  # predicts 90% for all
        ece = CalibratedBeliefEstimator._compute_ece(y_true, probs, n_bins=20)
        assert ece > 0.7

    def test_ece_non_negative(self) -> None:
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, 100)
        probs = rng.random(100)
        ece = CalibratedBeliefEstimator._compute_ece(y_true, probs)
        assert ece >= 0.0


class TestCalibrationMethodValidation:
    """calibration_method must be 'sigmoid' or 'isotonic'."""

    def test_isotonic_accepted(self) -> None:
        est = CalibratedBeliefEstimator(
            method="gbdt", smote=False, calibration_method="isotonic"
        )
        assert est._calibration_method == "isotonic"

    def test_sigmoid_accepted(self) -> None:
        est = CalibratedBeliefEstimator(
            method="gbdt", smote=False, calibration_method="sigmoid"
        )
        assert est._calibration_method == "sigmoid"

    def test_unknown_calibration_rejected(self) -> None:
        with pytest.raises(ValueError, match="calibration_method must be one of"):
            CalibratedBeliefEstimator(
                method="gbdt",
                smote=False,
                calibration_method="beta",
            )


class TestOverfitThresholdValidation:
    """overfit_threshold must be in (0, 1]."""

    def test_rejects_zero(self) -> None:
        with pytest.raises(ValueError, match=r"overfit_threshold must be in \(0, 1\]"):
            CalibratedBeliefEstimator(smote=False, overfit_threshold=0.0)

    def test_rejects_above_one(self) -> None:
        with pytest.raises(ValueError, match=r"overfit_threshold must be in \(0, 1\]"):
            CalibratedBeliefEstimator(smote=False, overfit_threshold=1.5)


class TestNNMethodGating:
    """
    stacked+nn methods require sklearn-compatible wrapper, which lands in
    Slice 9 (Shiremoot Fairness). Commit 3 raises NotImplementedError.
    """

    def test_stacked_plus_nn_raises_not_implemented(self) -> None:
        pytest.importorskip("torch")  # only run if torch is installed
        X, y = _make_signal_binary()
        est = CalibratedBeliefEstimator(method="stacked+nn", smote=False)
        with pytest.raises(NotImplementedError, match="Slice 9"):
            est.fit(X, y)
