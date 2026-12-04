"""
Unit tests for `_shannon_entropy()` (Commit 2, Pillar A Q1).

Shannon entropy in nats, with numerical stability via eps-clipping.

Target: coverage of the entropy function + all its edge-case guards.
Acceptance: all 9 cases pass; invariant checks hold under seed=42.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from shiremoot_finance.qmdp_shielded import _shannon_entropy


class TestShannonEntropy:
    """H(b) = -sum_s b(s) log b(s) with numerical stability."""

    # ------------------------------------------------------------------ #
    # Analytic reference values                                           #
    # ------------------------------------------------------------------ #

    def test_uniform_over_4_states_equals_log_4(self) -> None:
        """Uniform belief over 4 states → H = log(4) ≈ 1.386294."""
        dist = np.array([0.25, 0.25, 0.25, 0.25])
        assert abs(_shannon_entropy(dist) - math.log(4)) < 1e-6

    def test_uniform_over_2_states_equals_log_2(self) -> None:
        """Uniform belief over 2 states → H = log(2) ≈ 0.693147."""
        dist = np.array([0.5, 0.5])
        assert abs(_shannon_entropy(dist) - math.log(2)) < 1e-6

    def test_uniform_over_8_states_equals_log_8(self) -> None:
        """Uniform belief over 8 states → H = log(8) ≈ 2.079442."""
        dist = np.full(8, 1.0 / 8.0)
        assert abs(_shannon_entropy(dist) - math.log(8)) < 1e-6

    # ------------------------------------------------------------------ #
    # Dirac limit via eps clipping                                        #
    # ------------------------------------------------------------------ #

    def test_dirac_belief_near_zero_entropy(self) -> None:
        """Dirac (one-hot) belief → H → 0 (via eps=1e-12 clipping)."""
        dist = np.array([1.0, 0.0, 0.0, 0.0])
        h = _shannon_entropy(dist)
        # With eps=1e-12, each zero becomes ~1e-12, contributing
        # 3 * 1e-12 * ln(1e-12) ≈ -3e-12 * (-27.63) ≈ 8.3e-11
        assert 0.0 <= h < 1e-9, f"Expected near-zero entropy, got {h}"

    # ------------------------------------------------------------------ #
    # Input-validation edge cases                                         #
    # ------------------------------------------------------------------ #

    def test_all_zero_distribution_raises_value_error(self) -> None:
        """All-zero distribution is invalid (sum must be positive)."""
        dist = np.array([0.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="sum to a positive"):
            _shannon_entropy(dist)

    def test_empty_distribution_raises_value_error(self) -> None:
        """Empty distribution is invalid."""
        dist = np.array([])
        with pytest.raises(ValueError, match="non-empty"):
            _shannon_entropy(dist)

    def test_negative_entry_raises_value_error(self) -> None:
        """Negative probability is invalid."""
        dist = np.array([0.5, -0.1, 0.6])
        with pytest.raises(ValueError, match="non-negative"):
            _shannon_entropy(dist)

    # ------------------------------------------------------------------ #
    # Information-theoretic bounds                                        #
    # ------------------------------------------------------------------ #

    def test_non_uniform_belief_bounded_above_by_log_k(self) -> None:
        """H(b) ≤ log(k) for any belief over k states."""
        dist = np.array([0.6, 0.2, 0.1, 0.1])
        h = _shannon_entropy(dist)
        assert h < math.log(4)
        assert h > 0

    def test_concentrated_belief_low_entropy(self) -> None:
        """A near-deterministic belief has entropy < 0.1 nat."""
        dist = np.array([0.99, 0.003, 0.003, 0.004])
        h = _shannon_entropy(dist)
        assert h < 0.1

    # ------------------------------------------------------------------ #
    # Determinism contract                                                #
    # ------------------------------------------------------------------ #

    def test_deterministic_output(self) -> None:
        """Entropy is a pure function: same input → identical output."""
        dist = np.array([0.3, 0.3, 0.2, 0.2])
        h1 = _shannon_entropy(dist)
        h2 = _shannon_entropy(dist)
        assert h1 == h2
