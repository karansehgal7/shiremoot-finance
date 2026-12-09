"""
Integration tests for Shiremoot Finance H1-H6 falsifiable hypothesis suite
(Slice 10.5 Workstream 4).

Each hypothesis is evaluated against TWO datasets:
    - BUSN9860 (Taiwanese Kaggle, 3 temporal regimes)
    - Polish Companies Bankruptcy (UCI #365, 5 forecast-horizon regimes)

The test suite asserts PASS or NOT_APPLICABLE; a FAIL verdict fails the
test and surfaces the offending regimes via the pytest message.

When the operator has a local empirical-runner artefact (gitignored
artifacts/empirical_results_*.json), the suite additionally cross-checks
the local run against the committed reference, covering any drift
between reference and reproduction.

Test taxonomy (34 tests total):
  - H1 formal checks                                   (4)
  - H1_prime formal checks                             (3)
  - H3 formal checks                                   (3)
  - H4 formal checks                                   (4)
  - H5 formal checks                                   (4)
  - H6 formal checks                                   (4)
  - evaluate_all round-trip                            (2)
  - HypothesisVerdict + HypothesisOutcome dataclass    (4)
  - Cross-dataset invariants                           (3)
  - Local vs reference cross-check (optional run)      (3)
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from shiremoot_finance.hypotheses import (
    H1,
    H1_PRIME,
    H3,
    H4,
    H5,
    H6,
    HYPOTHESES,
    HypothesisOutcome,
    HypothesisVerdict,
    evaluate_all,
)

# ================================================================= #
# Group 1 — H1: Shield refuses to commit under high uncertainty (4) #
# ================================================================= #


class TestH1ShieldRefusalInvariant:
    def test_h1_holds_on_reference_busn9860(
        self, reference_busn9860: dict[str, Any]
    ) -> None:
        v = H1.evaluate(reference_busn9860)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h1_holds_on_reference_polish(
        self, reference_polish: dict[str, Any]
    ) -> None:
        v = H1.evaluate(reference_polish)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h1_fails_on_inconclusive_with_strictly_negative_ci(self) -> None:
        # Symmetric rule: INCONCLUSIVE verdict whose CI is strictly below
        # zero (i.e. does NOT straddle zero) is incoherent — the shield
        # should have called CHAMPION_WINS, not INCONCLUSIVE.
        bad_result = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "INCONCLUSIVE",
                    "champion_point": 0.4,
                    "challenger_point": 0.1,
                    "ci_lower": -0.4,
                    "ci_upper": -0.1,
                    "positive_fraction_holdout": 0.1,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H1.evaluate(bad_result)
        assert v.outcome is HypothesisOutcome.FAIL
        assert "offending_regimes" in v.details

    def test_h1_fails_on_synthetic_ci_upper_positive(self) -> None:
        # CHAMPION_WINS with CI upper bound >= 0 is incoherent
        bad_result = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "CHAMPION_WINS",
                    "champion_point": 0.8,
                    "challenger_point": 0.5,
                    "ci_lower": -0.3,
                    "ci_upper": 0.1,
                    "positive_fraction_holdout": 0.1,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H1.evaluate(bad_result)
        assert v.outcome is HypothesisOutcome.FAIL


# ================================================================= #
# Group 2 — H1': SM&CR accountability (3)                           #
# ================================================================= #


class TestH1PrimeAccountabilityInvariant:
    def test_h1_prime_holds_on_reference_busn9860(
        self, reference_busn9860: dict[str, Any]
    ) -> None:
        v = H1_PRIME.evaluate(reference_busn9860)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h1_prime_holds_on_reference_polish(
        self, reference_polish: dict[str, Any]
    ) -> None:
        v = H1_PRIME.evaluate(reference_polish)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h1_prime_fails_on_forced_but_commit(self) -> None:
        bad = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "CHAMPION_WINS",
                    "champion_point": 0.8,
                    "challenger_point": 0.3,
                    "ci_lower": -0.5,
                    "ci_upper": -0.2,
                    "positive_fraction_holdout": 0.2,
                    "forced_by_parsimony": True,
                }
            ]
        }
        v = H1_PRIME.evaluate(bad)
        assert v.outcome is HypothesisOutcome.FAIL


# ================================================================= #
# Group 3 — H3: Drift surfaces before degradation (3)               #
# ================================================================= #


class TestH3DriftExposure:
    def test_h3_on_reference_busn9860(
        self, reference_busn9860: dict[str, Any]
    ) -> None:
        v = H3.evaluate(reference_busn9860)
        # BUSN9860 has drift (6.15% -> 1.98% -> 1.54%) that should flag
        assert v.outcome in {
            HypothesisOutcome.PASS,
            HypothesisOutcome.NOT_APPLICABLE,
        }, v.rationale

    def test_h3_on_reference_polish(
        self, reference_polish: dict[str, Any]
    ) -> None:
        v = H3.evaluate(reference_polish)
        assert v.outcome in {
            HypothesisOutcome.PASS,
            HypothesisOutcome.NOT_APPLICABLE,
        }, v.rationale

    def test_h3_not_applicable_on_single_regime(self) -> None:
        single = {
            "regime_verdicts": [
                {
                    "regime_name": "solo",
                    "outcome": "INCONCLUSIVE",
                    "champion_point": 0.0,
                    "challenger_point": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "positive_fraction_holdout": 0.05,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H3.evaluate(single)
        assert v.outcome is HypothesisOutcome.NOT_APPLICABLE


# ================================================================= #
# Group 4 — H4: Parsimony cascade bites when both fail (4)          #
# ================================================================= #


class TestH4ParsimonyCascade:
    def test_h4_on_reference_busn9860(
        self, reference_busn9860: dict[str, Any]
    ) -> None:
        # BUSN9860: 3/3 INCONCLUSIVE; pre_stress + stress both have
        # champion_point=0 + challenger_point=0 → H4 directly applies
        v = H4.evaluate(reference_busn9860)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h4_on_reference_polish(
        self, reference_polish: dict[str, Any]
    ) -> None:
        # Polish: year_3 has both models at 0 → INCONCLUSIVE → H4 holds
        v = H4.evaluate(reference_polish)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h4_catches_both_zero_but_commit(self) -> None:
        bad = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "CHAMPION_WINS",
                    "champion_point": 0.0,
                    "challenger_point": 0.0,
                    "ci_lower": -0.1,
                    "ci_upper": -0.01,
                    "positive_fraction_holdout": 0.05,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H4.evaluate(bad)
        assert v.outcome is HypothesisOutcome.FAIL

    def test_h4_passes_when_only_one_model_fails(self) -> None:
        # Only challenger at 0 → H4 scope doesn't apply → PASS vacuously
        ok = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "CHAMPION_WINS",
                    "champion_point": 0.5,
                    "challenger_point": 0.0,
                    "ci_lower": -0.5,
                    "ci_upper": -0.3,
                    "positive_fraction_holdout": 0.1,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H4.evaluate(ok)
        assert v.outcome is HypothesisOutcome.PASS


# ================================================================= #
# Group 5 — H5: SMOTE+stacked recovers minority signal (4)          #
# ================================================================= #


class TestH5MinorityRecovery:
    def test_h5_on_reference_busn9860(
        self, reference_busn9860: dict[str, Any]
    ) -> None:
        # BUSN9860's post_stress has only 1.54% positive → no regime
        # clears the 4% threshold → NOT_APPLICABLE is acceptable
        v = H5.evaluate(reference_busn9860)
        assert v.outcome in {
            HypothesisOutcome.PASS,
            HypothesisOutcome.NOT_APPLICABLE,
        }, v.rationale

    def test_h5_on_reference_polish(
        self, reference_polish: dict[str, Any]
    ) -> None:
        # Polish year_1 (3.84%) is just below; year_4 (5.26%), year_5
        # (6.94%) are above → H5 should PASS (champion F1 > 0.15 on both)
        v = H5.evaluate(reference_polish)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h5_fails_when_no_recovery(self) -> None:
        # Scope condition: pf_holdout >= 0.04 AND n_train >= 2000. Champion
        # F1 of 0.05 is below the 0.15 recovery threshold → FAIL expected.
        bad = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "INCONCLUSIVE",
                    "champion_point": 0.05,
                    "challenger_point": 0.0,
                    "ci_lower": -0.1,
                    "ci_upper": 0.0,
                    "positive_fraction_holdout": 0.08,
                    "n_train": 10000,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H5.evaluate(bad)
        assert v.outcome is HypothesisOutcome.FAIL

    def test_h5_not_applicable_on_only_extreme_imbalance(self) -> None:
        # pf_holdout < 0.04 → out of scope → NOT_APPLICABLE
        extreme = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "INCONCLUSIVE",
                    "champion_point": 0.0,
                    "challenger_point": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "positive_fraction_holdout": 0.01,
                    "n_train": 10000,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H5.evaluate(extreme)
        assert v.outcome is HypothesisOutcome.NOT_APPLICABLE

    def test_h5_not_applicable_on_insufficient_n_train(self) -> None:
        # pf_holdout >= 0.04 but n_train < 2000 → out of scope
        small = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "INCONCLUSIVE",
                    "champion_point": 0.0,
                    "challenger_point": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "positive_fraction_holdout": 0.06,
                    "n_train": 1000,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H5.evaluate(small)
        assert v.outcome is HypothesisOutcome.NOT_APPLICABLE


# ================================================================= #
# Group 6 — H6: NN challenger doesn't beat SMOTE champion (4)       #
# ================================================================= #


class TestH6ChallengerLimit:
    def test_h6_on_reference_busn9860(
        self, reference_busn9860: dict[str, Any]
    ) -> None:
        # BUSN9860 is all < 10% positive → H6 in scope; no
        # CHALLENGER_WINS anywhere → PASS
        v = H6.evaluate(reference_busn9860)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h6_on_reference_polish(
        self, reference_polish: dict[str, Any]
    ) -> None:
        # All 5 Polish horizons < 10% positive → H6 in scope; 4 of 5
        # are CHAMPION_WINS, 1 is INCONCLUSIVE → no CHALLENGER_WINS → PASS
        v = H6.evaluate(reference_polish)
        assert v.outcome is HypothesisOutcome.PASS, v.rationale

    def test_h6_fails_on_synthetic_challenger_wins_at_low_pf(self) -> None:
        bad = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "CHALLENGER_WINS",
                    "champion_point": 0.1,
                    "challenger_point": 0.4,
                    "ci_lower": 0.1,
                    "ci_upper": 0.3,
                    "positive_fraction_holdout": 0.05,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H6.evaluate(bad)
        assert v.outcome is HypothesisOutcome.FAIL

    def test_h6_allows_challenger_wins_at_high_pf(self) -> None:
        # At 25% positive, CHALLENGER_WINS is allowed by H6 (out of scope)
        allowed = {
            "regime_verdicts": [
                {
                    "regime_name": "fake",
                    "outcome": "CHALLENGER_WINS",
                    "champion_point": 0.2,
                    "challenger_point": 0.5,
                    "ci_lower": 0.1,
                    "ci_upper": 0.3,
                    "positive_fraction_holdout": 0.25,
                    "forced_by_parsimony": False,
                }
            ]
        }
        v = H6.evaluate(allowed)
        assert v.outcome is HypothesisOutcome.PASS


# ================================================================= #
# Group 7 — evaluate_all + registry (2)                             #
# ================================================================= #


class TestEvaluateAll:
    def test_evaluate_all_covers_all_six_on_busn9860(
        self, reference_busn9860: dict[str, Any]
    ) -> None:
        verdicts = evaluate_all(reference_busn9860)
        assert set(verdicts.keys()) == {
            "H1", "H1_prime", "H3", "H4", "H5", "H6"
        }
        # No hypothesis should FAIL on the shipped reference
        failed = {
            hid: v for hid, v in verdicts.items() if v.failed
        }
        assert not failed, f"Reference BUSN9860 failed hypotheses: {failed}"

    def test_evaluate_all_covers_all_six_on_polish(
        self, reference_polish: dict[str, Any]
    ) -> None:
        verdicts = evaluate_all(reference_polish)
        assert set(verdicts.keys()) == {
            "H1", "H1_prime", "H3", "H4", "H5", "H6"
        }
        failed = {
            hid: v for hid, v in verdicts.items() if v.failed
        }
        assert not failed, f"Reference Polish failed hypotheses: {failed}"


# ================================================================= #
# Group 8 — Dataclass guards (4)                                    #
# ================================================================= #


class TestDataclassGuards:
    def test_verdict_is_frozen(self) -> None:
        v = HypothesisVerdict(
            hid="X", outcome=HypothesisOutcome.PASS, rationale="ok"
        )
        with pytest.raises(FrozenInstanceError):
            v.hid = "Y"  # type: ignore[misc]

    def test_verdict_passed_property(self) -> None:
        v = HypothesisVerdict(
            hid="X", outcome=HypothesisOutcome.PASS, rationale="ok"
        )
        assert v.passed is True
        assert v.failed is False

    def test_verdict_failed_property(self) -> None:
        v = HypothesisVerdict(
            hid="X", outcome=HypothesisOutcome.FAIL, rationale="no"
        )
        assert v.passed is False
        assert v.failed is True

    def test_registry_has_six_hypotheses(self) -> None:
        assert len(HYPOTHESES) == 6
        assert {h.hid for h in HYPOTHESES} == {
            "H1", "H1_prime", "H3", "H4", "H5", "H6"
        }
        # Every hypothesis has a non-empty natural-language claim
        for h in HYPOTHESES:
            assert len(h.claim) > 50
            assert h.pillar in {"A", "B", "C"}


# ================================================================= #
# Group 9 — Cross-dataset invariants (3)                            #
# ================================================================= #


class TestCrossDatasetInvariants:
    def test_h1_holds_on_both_datasets(
        self,
        reference_busn9860: dict[str, Any],
        reference_polish: dict[str, Any],
    ) -> None:
        for label, result in [
            ("BUSN9860", reference_busn9860),
            ("Polish", reference_polish),
        ]:
            v = H1.evaluate(result)
            assert v.outcome is HypothesisOutcome.PASS, (
                f"H1 failed on {label}: {v.rationale}"
            )

    def test_h4_holds_on_both_datasets(
        self,
        reference_busn9860: dict[str, Any],
        reference_polish: dict[str, Any],
    ) -> None:
        for label, result in [
            ("BUSN9860", reference_busn9860),
            ("Polish", reference_polish),
        ]:
            v = H4.evaluate(result)
            assert v.outcome is HypothesisOutcome.PASS, (
                f"H4 failed on {label}: {v.rationale}"
            )

    def test_h6_holds_on_both_datasets(
        self,
        reference_busn9860: dict[str, Any],
        reference_polish: dict[str, Any],
    ) -> None:
        for label, result in [
            ("BUSN9860", reference_busn9860),
            ("Polish", reference_polish),
        ]:
            v = H6.evaluate(result)
            assert v.outcome is HypothesisOutcome.PASS, (
                f"H6 failed on {label}: {v.rationale}"
            )


# ================================================================= #
# Group 10 — Local vs reference cross-check (optional) (3)          #
# ================================================================= #


class TestLocalArtefactCrossCheck:
    """
    These tests run only when the operator has a local artefact in
    artifacts/. CI skips them because artifacts/*.json is gitignored.
    """

    def test_local_busn9860_matches_reference_verdicts(
        self,
        reference_busn9860: dict[str, Any],
        local_busn9860: dict[str, Any] | None,
    ) -> None:
        if local_busn9860 is None:
            pytest.skip("No local artifacts/empirical_results_busn9860.json")
        ref_outcomes = [v["outcome"] for v in reference_busn9860["regime_verdicts"]]
        loc_outcomes = [v["outcome"] for v in local_busn9860["regime_verdicts"]]
        assert ref_outcomes == loc_outcomes, (
            f"Local verdicts {loc_outcomes} drift from reference "
            f"{ref_outcomes}. Re-run empirical runner or update fixture."
        )

    def test_local_polish_matches_reference_verdicts(
        self,
        reference_polish: dict[str, Any],
        local_polish: dict[str, Any] | None,
    ) -> None:
        if local_polish is None:
            pytest.skip("No local artifacts/empirical_results_polish.json")
        ref_outcomes = [v["outcome"] for v in reference_polish["regime_verdicts"]]
        loc_outcomes = [v["outcome"] for v in local_polish["regime_verdicts"]]
        assert ref_outcomes == loc_outcomes

    def test_local_h1_h6_all_hold_if_present(
        self,
        local_busn9860: dict[str, Any] | None,
        local_polish: dict[str, Any] | None,
    ) -> None:
        if local_busn9860 is None and local_polish is None:
            pytest.skip("No local artefacts present")
        for label, result in [
            ("local_busn9860", local_busn9860),
            ("local_polish", local_polish),
        ]:
            if result is None:
                continue
            verdicts = evaluate_all(result)
            failed = {hid: v for hid, v in verdicts.items() if v.failed}
            assert not failed, f"{label} failed hypotheses: {failed}"
