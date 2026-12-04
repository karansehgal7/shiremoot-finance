"""
Unit tests for `_gate()` — the pure four-layer gate function (Commit 2).

Layers (in evaluation order):
    1. point-score gate  (optional): point_score  >= theta
    2. lower-bound gate  (optional): lower_bound  >= theta
    3. entropy gate      (always):   entropy      <= entropy_max
    4. tail-risk gate    (always):   tail_risk    <= tail_risk_max

Overall-pass: every evaluated layer must pass. First-failure-wins
precedence on `first_failing_layer`.

Target: 12+ cases covering all 16 (2^4) gate-combination states + the
optional-layer modes + boundary conditions.
"""
from __future__ import annotations

import pytest

from shiremoot_finance.qmdp_shielded import _gate

# Helper: standard "safe" inputs where all four layers pass.
_SAFE_INPUTS: dict[str, float] = {
    "point_score": 0.90,
    "lower_bound": 0.80,
    "theta": 0.75,
    "entropy": 0.5,
    "entropy_max": 1.0,
    "tail_risk": 0.02,
    "tail_risk_max": 0.08,
}


class TestGateAllFourLayers:
    """All four layers evaluated (point + lower + theta all supplied)."""

    # ------------------------------------------------------------------ #
    # All pass                                                           #
    # ------------------------------------------------------------------ #

    def test_all_four_layers_pass_overall_pass_true(self) -> None:
        r = _gate(**_SAFE_INPUTS)  # type: ignore[arg-type]
        assert r.overall_pass is True
        assert r.first_failing_layer is None
        assert r.passes_point_gate is True
        assert r.passes_lower_gate is True
        assert r.passes_entropy_gate is True
        assert r.passes_tail_risk_gate is True

    # ------------------------------------------------------------------ #
    # Exactly one layer fails (×4) — each correctly attributed            #
    # ------------------------------------------------------------------ #

    def test_only_point_score_fails(self) -> None:
        r = _gate(**{**_SAFE_INPUTS, "point_score": 0.70})  # type: ignore[arg-type]
        assert r.overall_pass is False
        assert r.first_failing_layer == "point_score"
        assert r.passes_point_gate is False
        assert r.passes_lower_gate is True
        assert r.passes_entropy_gate is True
        assert r.passes_tail_risk_gate is True

    def test_only_lower_bound_fails(self) -> None:
        r = _gate(**{**_SAFE_INPUTS, "lower_bound": 0.70})  # type: ignore[arg-type]
        assert r.overall_pass is False
        assert r.first_failing_layer == "lower_bound"
        assert r.passes_point_gate is True
        assert r.passes_lower_gate is False

    def test_only_entropy_fails(self) -> None:
        r = _gate(**{**_SAFE_INPUTS, "entropy": 1.5})  # type: ignore[arg-type]
        assert r.overall_pass is False
        assert r.first_failing_layer == "entropy"
        assert r.passes_entropy_gate is False

    def test_only_tail_risk_fails(self) -> None:
        r = _gate(**{**_SAFE_INPUTS, "tail_risk": 0.15})  # type: ignore[arg-type]
        assert r.overall_pass is False
        assert r.first_failing_layer == "tail_risk"
        assert r.passes_tail_risk_gate is False

    # ------------------------------------------------------------------ #
    # Multiple layers fail — first-failure-wins precedence                #
    # ------------------------------------------------------------------ #

    def test_multiple_fail_point_score_wins(self) -> None:
        r = _gate(**{  # type: ignore[arg-type]
            **_SAFE_INPUTS,
            "point_score": 0.60,
            "lower_bound": 0.50,
            "entropy": 1.5,
            "tail_risk": 0.15,
        })
        assert r.overall_pass is False
        assert r.first_failing_layer == "point_score"

    def test_multiple_fail_lower_wins_when_point_passes(self) -> None:
        r = _gate(**{  # type: ignore[arg-type]
            **_SAFE_INPUTS,
            "lower_bound": 0.50,
            "entropy": 1.5,
            "tail_risk": 0.15,
        })
        assert r.overall_pass is False
        assert r.first_failing_layer == "lower_bound"

    def test_entropy_wins_over_tail_risk_when_both_fail(self) -> None:
        r = _gate(**{  # type: ignore[arg-type]
            **_SAFE_INPUTS,
            "entropy": 1.5,
            "tail_risk": 0.15,
        })
        assert r.overall_pass is False
        assert r.first_failing_layer == "entropy"


class TestGateOptionalLayers:
    """Point and lower gates skip when theta OR their input is None."""

    def test_point_and_lower_none_only_entropy_and_tail_risk_evaluated(self) -> None:
        r = _gate(
            point_score=None,
            lower_bound=None,
            theta=None,
            entropy=0.5,
            entropy_max=1.0,
            tail_risk=0.02,
            tail_risk_max=0.08,
        )
        assert r.passes_point_gate is None
        assert r.passes_lower_gate is None
        assert r.passes_entropy_gate is True
        assert r.passes_tail_risk_gate is True
        assert r.overall_pass is True

    def test_theta_none_disables_both_point_and_lower(self) -> None:
        """When theta is None, point_score and lower_bound are ignored."""
        r = _gate(
            point_score=0.70,  # would fail if theta=0.75 were supplied
            lower_bound=0.80,
            theta=None,
            entropy=0.5,
            entropy_max=1.0,
            tail_risk=0.02,
            tail_risk_max=0.08,
        )
        assert r.passes_point_gate is None
        assert r.passes_lower_gate is None
        assert r.overall_pass is True

    def test_only_entropy_fails_in_reduced_2_layer_mode(self) -> None:
        r = _gate(
            point_score=None,
            lower_bound=None,
            theta=None,
            entropy=1.5,
            entropy_max=1.0,
            tail_risk=0.02,
            tail_risk_max=0.08,
        )
        assert r.overall_pass is False
        assert r.first_failing_layer == "entropy"

    def test_only_tail_risk_fails_in_reduced_2_layer_mode(self) -> None:
        r = _gate(
            point_score=None,
            lower_bound=None,
            theta=None,
            entropy=0.5,
            entropy_max=1.0,
            tail_risk=0.15,
            tail_risk_max=0.08,
        )
        assert r.overall_pass is False
        assert r.first_failing_layer == "tail_risk"

    def test_only_point_supplied_still_evaluates_when_theta_supplied(self) -> None:
        """Point-score gate fires even when lower_bound is None."""
        r = _gate(
            point_score=0.70,
            lower_bound=None,
            theta=0.75,
            entropy=0.5,
            entropy_max=1.0,
            tail_risk=0.02,
            tail_risk_max=0.08,
        )
        assert r.passes_point_gate is False
        assert r.passes_lower_gate is None
        assert r.first_failing_layer == "point_score"


class TestGateBoundaryConditions:
    """At the boundary (equality), gates are inclusive (>= or <=)."""

    def test_point_equals_theta_passes(self) -> None:
        r = _gate(**{**_SAFE_INPUTS, "point_score": 0.75})  # type: ignore[arg-type]
        assert r.passes_point_gate is True

    def test_lower_equals_theta_passes(self) -> None:
        r = _gate(**{**_SAFE_INPUTS, "lower_bound": 0.75})  # type: ignore[arg-type]
        assert r.passes_lower_gate is True

    def test_entropy_equals_max_passes(self) -> None:
        r = _gate(
            point_score=None,
            lower_bound=None,
            theta=None,
            entropy=1.0,
            entropy_max=1.0,
            tail_risk=0.02,
            tail_risk_max=0.08,
        )
        assert r.passes_entropy_gate is True
        assert r.overall_pass is True

    def test_tail_risk_equals_max_passes(self) -> None:
        r = _gate(
            point_score=None,
            lower_bound=None,
            theta=None,
            entropy=0.5,
            entropy_max=1.0,
            tail_risk=0.08,
            tail_risk_max=0.08,
        )
        assert r.passes_tail_risk_gate is True
        assert r.overall_pass is True


class TestGateResultSemantics:
    """`GateResult.evaluated_layers` reports non-None layers correctly."""

    def test_evaluated_layers_full_4_layer(self) -> None:
        r = _gate(**_SAFE_INPUTS)  # type: ignore[arg-type]
        assert r.evaluated_layers == ("point_score", "lower_bound", "entropy", "tail_risk")

    def test_evaluated_layers_reduced_mode(self) -> None:
        r = _gate(
            point_score=None,
            lower_bound=None,
            theta=None,
            entropy=0.5,
            entropy_max=1.0,
            tail_risk=0.02,
            tail_risk_max=0.08,
        )
        assert r.evaluated_layers == ("entropy", "tail_risk")

    def test_evaluated_layers_only_point_supplied(self) -> None:
        r = _gate(
            point_score=0.80,
            lower_bound=None,
            theta=0.75,
            entropy=0.5,
            entropy_max=1.0,
            tail_risk=0.02,
            tail_risk_max=0.08,
        )
        assert r.evaluated_layers == ("point_score", "entropy", "tail_risk")

    def test_gate_result_is_immutable_frozen_dataclass(self) -> None:
        r = _gate(**_SAFE_INPUTS)  # type: ignore[arg-type]
        with pytest.raises(Exception):
            r.overall_pass = False  # type: ignore[misc]
