"""
Unit tests for `shiremoot_finance.nn_challenger` — Slice 9 Commit 5.

Coverage targets (per roadmap v2.2 §6 Slice 9, ≥90% statement coverage):
  - MLP architecture                              (6 tests)
  - Bootstrap-CI correctness                      (8 tests)
  - Verdict dispatch (champion/challenger/incl.)  (6 tests)
  - Integration with ConformalDecision cascade    (4 tests)
  - Validation + edge guards                      (8 tests)
  - ChampionChallengerVerdict dataclass           (3 tests)
Total: 35 tests.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest

from shiremoot_finance.nn_challenger import (
    BootstrapComparator,
    MetricName,
    PyTorchNNChallenger,
    VerdictOutcome,
)

# ----------------------------------------------------------------- #
# Fixtures                                                           #
# ----------------------------------------------------------------- #


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def balanced_labels(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, size=200).astype(np.int32)


@pytest.fixture
def imbalanced_labels(rng: np.random.Generator) -> np.ndarray:
    y = np.zeros(200, dtype=np.int32)
    y[:20] = 1  # 10% positives
    rng.shuffle(y)
    return y


@pytest.fixture
def equal_scores(rng: np.random.Generator) -> np.ndarray:
    return rng.random(200)


@pytest.fixture
def small_X(rng: np.random.Generator) -> np.ndarray:
    return rng.random((32, 10)).astype(np.float32)


def _make_parsimony_decision(parsimony: bool) -> SimpleNamespace:
    """Stub mimicking Commit 4 ConformalDecision for parsimony cascade."""
    return SimpleNamespace(parsimony_flag=parsimony)


# ================================================================= #
# Group 1 — MLP architecture (6 tests)                              #
# ================================================================= #


class TestMLPArchitecture:
    def test_constructor_builds_sequential_net(self) -> None:
        import torch.nn as nn

        chal = PyTorchNNChallenger(input_dim=10)
        assert isinstance(chal.net, nn.Sequential)

    def test_net_has_three_hidden_layers(self) -> None:
        import torch.nn as nn

        chal = PyTorchNNChallenger(input_dim=10, hidden_dim=64)
        # 3 hidden blocks × 4 layers (Linear, BN, ReLU, Dropout) + 1 output = 13
        assert len(chal.net) == 13
        # 4 Linear total: 3 hidden + 1 output
        linears = [m for m in chal.net if isinstance(m, nn.Linear)]
        assert len(linears) == 4
        bns = [m for m in chal.net if isinstance(m, nn.BatchNorm1d)]
        assert len(bns) == 3
        dropouts = [m for m in chal.net if isinstance(m, nn.Dropout)]
        assert len(dropouts) == 3

    def test_dropout_probability_applied(self) -> None:
        import torch.nn as nn

        chal = PyTorchNNChallenger(input_dim=10, dropout=0.35)
        dropouts = [m for m in chal.net if isinstance(m, nn.Dropout)]
        for d in dropouts:
            assert d.p == pytest.approx(0.35)

    def test_predict_proba_output_shape(
        self, small_X: np.ndarray
    ) -> None:
        chal = PyTorchNNChallenger(input_dim=10)
        probs = chal.predict_proba(small_X)
        assert probs.shape == (32,)

    def test_predict_proba_in_unit_interval(
        self, small_X: np.ndarray
    ) -> None:
        chal = PyTorchNNChallenger(input_dim=10)
        probs = chal.predict_proba(small_X)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    def test_predict_proba_is_deterministic_in_eval(
        self, small_X: np.ndarray
    ) -> None:
        chal = PyTorchNNChallenger(input_dim=10, seed=42)
        p1 = chal.predict_proba(small_X)
        p2 = chal.predict_proba(small_X)
        np.testing.assert_allclose(p1, p2)


# ================================================================= #
# Group 2 — Bootstrap-CI correctness (8 tests)                      #
# ================================================================= #


class TestBootstrapCI:
    def test_identical_scores_center_ci_on_zero(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=500, seed=0)
        v = comp.compare(equal_scores, equal_scores, balanced_labels)
        # Identical models → difference is identically zero, CI collapses
        assert v.difference_point == pytest.approx(0.0, abs=1e-9)
        assert v.ci_lower == pytest.approx(0.0, abs=1e-9)
        assert v.ci_upper == pytest.approx(0.0, abs=1e-9)

    def test_identical_scores_yield_inconclusive(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=500, seed=0)
        v = comp.compare(equal_scores, equal_scores, balanced_labels)
        assert v.outcome is VerdictOutcome.INCONCLUSIVE

    def test_seed_determinism_same_seed(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        chal = rng.random(200)
        comp1 = BootstrapComparator(n_boot=500, seed=42)
        comp2 = BootstrapComparator(n_boot=500, seed=42)
        v1 = comp1.compare(equal_scores, chal, balanced_labels)
        v2 = comp2.compare(equal_scores, chal, balanced_labels)
        assert v1.ci_lower == v2.ci_lower
        assert v1.ci_upper == v2.ci_upper

    def test_seed_variation_different_seeds(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        chal = rng.random(200)
        comp1 = BootstrapComparator(n_boot=500, seed=1)
        comp2 = BootstrapComparator(n_boot=500, seed=7)
        v1 = comp1.compare(equal_scores, chal, balanced_labels)
        v2 = comp2.compare(equal_scores, chal, balanced_labels)
        # Different seeds → different bootstrap draws → generally different CI
        assert not (
            v1.ci_lower == v2.ci_lower and v1.ci_upper == v2.ci_upper
        )

    def test_challenger_strictly_better_yields_positive_ci(
        self,
        balanced_labels: np.ndarray,
    ) -> None:
        # Challenger predicts labels perfectly; champion predicts noise
        champion = np.full_like(balanced_labels, 0.5, dtype=np.float64)
        challenger = balanced_labels.astype(np.float64)
        comp = BootstrapComparator(n_boot=500, seed=0)
        v = comp.compare(
            champion, challenger, balanced_labels, metric=MetricName.F1
        )
        assert v.ci_lower > 0.0
        assert v.outcome is VerdictOutcome.CHALLENGER_WINS

    def test_champion_strictly_better_yields_negative_ci(
        self,
        balanced_labels: np.ndarray,
    ) -> None:
        # Champion predicts labels perfectly; challenger predicts noise
        challenger = np.full_like(balanced_labels, 0.5, dtype=np.float64)
        champion = balanced_labels.astype(np.float64)
        comp = BootstrapComparator(n_boot=500, seed=0)
        v = comp.compare(
            champion, challenger, balanced_labels, metric=MetricName.F1
        )
        assert v.ci_upper < 0.0
        assert v.outcome is VerdictOutcome.CHAMPION_WINS

    def test_roc_auc_metric_computes_correctly(
        self,
        balanced_labels: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        champion = rng.random(200)
        challenger = rng.random(200)
        comp = BootstrapComparator(n_boot=200, seed=0)
        v = comp.compare(
            champion, challenger, balanced_labels, metric=MetricName.ROC_AUC
        )
        assert v.metric is MetricName.ROC_AUC
        assert 0.0 <= v.champion_point <= 1.0
        assert 0.0 <= v.challenger_point <= 1.0

    def test_ci_width_property(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        chal = rng.random(200)
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(equal_scores, chal, balanced_labels)
        assert v.ci_width == pytest.approx(v.ci_upper - v.ci_lower)


# ================================================================= #
# Group 3 — Verdict dispatch (6 tests)                              #
# ================================================================= #


class TestVerdictDispatch:
    def test_challenger_wins_when_ci_entirely_positive(
        self, balanced_labels: np.ndarray
    ) -> None:
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(
            np.full(200, 0.5),
            balanced_labels.astype(np.float64),
            balanced_labels,
        )
        assert v.outcome is VerdictOutcome.CHALLENGER_WINS

    def test_champion_wins_when_ci_entirely_negative(
        self, balanced_labels: np.ndarray
    ) -> None:
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(
            balanced_labels.astype(np.float64),
            np.full(200, 0.5),
            balanced_labels,
        )
        assert v.outcome is VerdictOutcome.CHAMPION_WINS

    def test_inconclusive_when_ci_straddles_zero(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(equal_scores, equal_scores, balanced_labels)
        assert v.outcome is VerdictOutcome.INCONCLUSIVE
        assert v.ci_contains_zero is True

    def test_ci_contains_zero_property(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(equal_scores, equal_scores, balanced_labels)
        assert v.ci_contains_zero is True

    def test_metric_name_string_dispatch(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=100, seed=0)
        # Can pass a string
        v = comp.compare(
            equal_scores, equal_scores, balanced_labels, metric="f1"
        )
        assert v.metric is MetricName.F1

    def test_extra_context_passed_through(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=100, seed=0)
        v = comp.compare(
            equal_scores,
            equal_scores,
            balanced_labels,
            extra_context={"ticket": "SLICE-9-C5"},
        )
        assert v.extra_context == {"ticket": "SLICE-9-C5"}


# ================================================================= #
# Group 4 — Integration with ConformalDecision parsimony cascade (4) #
# ================================================================= #


class TestParsimonyCascade:
    """
    The Finding 2 cascade: when a ConformalDecision carries
    parsimony_flag=True, the verdict MUST be INCONCLUSIVE regardless of
    what the bootstrap CI says. This is SS1/23 Principle 3 bite.
    """

    def test_parsimony_flag_forces_inconclusive_when_challenger_wins_ci(
        self, balanced_labels: np.ndarray
    ) -> None:
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(
            np.full(200, 0.5),
            balanced_labels.astype(np.float64),
            balanced_labels,
            conformal_decision=_make_parsimony_decision(True),
        )
        # Without cascade this would be CHALLENGER_WINS
        assert v.outcome is VerdictOutcome.INCONCLUSIVE
        assert v.forced_by_parsimony is True
        # But the CI itself must still be positive — we audit the ask, not forget it
        assert v.ci_lower > 0.0

    def test_parsimony_flag_forces_inconclusive_when_champion_wins_ci(
        self, balanced_labels: np.ndarray
    ) -> None:
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(
            balanced_labels.astype(np.float64),
            np.full(200, 0.5),
            balanced_labels,
            conformal_decision=_make_parsimony_decision(True),
        )
        assert v.outcome is VerdictOutcome.INCONCLUSIVE
        assert v.forced_by_parsimony is True
        assert v.ci_upper < 0.0

    def test_parsimony_false_does_not_force(
        self, balanced_labels: np.ndarray
    ) -> None:
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(
            np.full(200, 0.5),
            balanced_labels.astype(np.float64),
            balanced_labels,
            conformal_decision=_make_parsimony_decision(False),
        )
        assert v.outcome is VerdictOutcome.CHALLENGER_WINS
        assert v.forced_by_parsimony is False

    def test_no_decision_passed_defaults_to_not_forced(
        self, balanced_labels: np.ndarray
    ) -> None:
        comp = BootstrapComparator(n_boot=300, seed=0)
        v = comp.compare(
            np.full(200, 0.5),
            balanced_labels.astype(np.float64),
            balanced_labels,
        )
        assert v.forced_by_parsimony is False


# ================================================================= #
# Group 5 — Validation + edge guards (8 tests)                      #
# ================================================================= #


class TestValidation:
    def test_rejects_shape_mismatch(
        self, balanced_labels: np.ndarray
    ) -> None:
        comp = BootstrapComparator(n_boot=100, seed=0)
        with pytest.raises(ValueError, match="Shape mismatch"):
            comp.compare(
                np.zeros(100), np.zeros(200), balanced_labels
            )

    def test_rejects_non_1d(self) -> None:
        comp = BootstrapComparator(n_boot=100, seed=0)
        # All three same shape (so shape-mismatch guard doesn't fire first),
        # but all 2-D so the ndim guard bites.
        with pytest.raises(ValueError, match="1-D"):
            comp.compare(
                np.zeros((200, 2)),
                np.zeros((200, 2)),
                np.zeros((200, 2), dtype=np.int32),
            )

    def test_rejects_empty_inputs(self) -> None:
        comp = BootstrapComparator(n_boot=100, seed=0)
        with pytest.raises(ValueError, match="Empty"):
            comp.compare(
                np.array([]), np.array([]), np.array([], dtype=np.int32)
            )

    def test_rejects_non_binary_labels(
        self, equal_scores: np.ndarray
    ) -> None:
        comp = BootstrapComparator(n_boot=100, seed=0)
        y_bad = np.array([0, 1, 2] * 67, dtype=np.int32)[:200]
        with pytest.raises(ValueError, match="0, 1"):
            comp.compare(equal_scores, equal_scores, y_bad)

    def test_rejects_out_of_range_threshold(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=100, seed=0)
        with pytest.raises(ValueError, match="threshold"):
            comp.compare(
                equal_scores, equal_scores, balanced_labels, threshold=1.5
            )

    def test_constructor_rejects_too_few_bootstraps(self) -> None:
        with pytest.raises(ValueError, match="n_boot"):
            BootstrapComparator(n_boot=5, seed=0)

    def test_constructor_rejects_bad_alpha(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            BootstrapComparator(n_boot=100, alpha=1.5, seed=0)

    def test_challenger_rejects_bad_input_dim(self) -> None:
        with pytest.raises(ValueError, match="input_dim"):
            PyTorchNNChallenger(input_dim=0)


# ================================================================= #
# Group 6 — ChampionChallengerVerdict dataclass (3 tests)           #
# ================================================================= #


class TestVerdictDataclass:
    def test_verdict_is_frozen(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=100, seed=0)
        v = comp.compare(equal_scores, equal_scores, balanced_labels)
        with pytest.raises(FrozenInstanceError):
            v.outcome = VerdictOutcome.CHAMPION_WINS  # type: ignore[misc]

    def test_verdict_carries_metric_name_and_seed(
        self,
        equal_scores: np.ndarray,
        balanced_labels: np.ndarray,
    ) -> None:
        comp = BootstrapComparator(n_boot=137, seed=99)
        v = comp.compare(equal_scores, equal_scores, balanced_labels)
        assert v.n_boot == 137
        assert v.seed == 99

    def test_challenger_rejects_bad_dropout(self) -> None:
        with pytest.raises(ValueError, match="dropout"):
            PyTorchNNChallenger(input_dim=10, dropout=1.0)
