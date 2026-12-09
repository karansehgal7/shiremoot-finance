"""
Shiremoot Finance — Pillar A/B/C: Formal H1-H6 Falsifiable Hypothesis Suite
(Slice 10.5 Workstream 4).

Codifies the six research hypotheses that underpin the Shielded Q-MDP
architecture as *statistically falsifiable* claims over the per-regime
verdicts produced by `empirical_runner.EmpiricalRunner`.

Each hypothesis is implemented as a `Hypothesis` frozen dataclass with:
  - A unique `hid` (e.g. "H1", "H1_prime", "H4")
  - A natural-language `claim` (reviewer-readable)
  - An `evaluate(result)` method that returns a `HypothesisVerdict`
    carrying PASS / FAIL / NOT_APPLICABLE + a human-readable rationale

Mapping to the four-Pillar framework (locked 1 December 2026):

| Hyp | Pillar | Research question |
|-----|--------|-------------------|
| H1  | Pillar A Q1  | Four-layer gate refuses to commit when conformal
                     uncertainty exceeds the tier threshold |
| H1' | Pillar A Q1' | Theta override requires non-empty SMF audit note +
                     holder identifier (operationalisation of SM&CR
                     accountability) |
| H3  | Pillar B Q1  | Regime-split drift surfaces before champion F1
                     materially degrades |
| H4  | Pillar B Q2  | Parsimony cascade fires on windows where neither
                     champion nor challenger can be defended |
| H5  | Pillar C Q1  | SMOTE + stacked ensemble recovers minority-class
                     signal above a no-detection baseline under
                     extreme imbalance |
| H6  | Pillar C Q2  | Neural challenger does NOT beat the SMOTE-balanced
                     champion under positive rate < 10% |

H2 (Pillar A Q2 — active sensing) is intentionally NOT in this module;
it is re-homed to the Shiremoot Forecasting repo per the 6 December
2026 re-homing decision (active sensing is a sequential / time-series
decision concept, not a binary-classification one).

The caller feeds each hypothesis a parsed `empirical_runner.EmpiricalRunResult`
(or its equivalent as a `dict` from `json.load`) and receives a verdict.
The `tests/integration/test_hypotheses.py` test suite asserts the full
set over the shipped reference snapshots and (optionally) the local
`artifacts/empirical_results_*.json` files.

References:
    - Roadmap v2.2 §5 DAG (original Commit 9 = integration + H1-H6 tests)
    - memory /areas/clarum-build.md: Slice 10.5 W4 scope lock 8 Dec 2026
    - BUSN9860 + Polish per-regime verdicts in artifacts/empirical_results_*.json
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping


class HypothesisOutcome(str, Enum):
    """Verdict outcome from evaluating a hypothesis."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class HypothesisVerdict:
    """
    Immutable outcome of a hypothesis evaluation.

    Attributes:
        hid:         Hypothesis identifier (e.g. "H1").
        outcome:     PASS / FAIL / NOT_APPLICABLE.
        rationale:   Human-readable explanation suitable for the §Results
                     appendix of the methods paper.
        details:     Structured per-regime detail for the test report.
    """

    hid: str
    outcome: HypothesisOutcome
    rationale: str
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.outcome is HypothesisOutcome.PASS

    @property
    def failed(self) -> bool:
        return self.outcome is HypothesisOutcome.FAIL


# ---------------------------------------------------------------------- #
# Hypothesis frame                                                        #
# ---------------------------------------------------------------------- #


@dataclass(frozen=True)
class Hypothesis:
    """
    A single falsifiable claim with a concrete evaluator.

    Attributes:
        hid:        Short identifier.
        pillar:     Pillar tag (A, B, or C).
        claim:      One-paragraph natural-language claim.
        evaluator:  Callable that takes the loaded result dict and returns
                    a HypothesisVerdict.
    """

    hid: str
    pillar: str
    claim: str
    evaluator: Callable[[Mapping[str, Any]], HypothesisVerdict]

    def evaluate(self, result: Mapping[str, Any]) -> HypothesisVerdict:
        return self.evaluator(result)


# ---------------------------------------------------------------------- #
# Helper: tolerance for floating-point comparison                         #
# ---------------------------------------------------------------------- #

_EPSILON = 1e-9


def _regime_verdicts(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    v = result.get("regime_verdicts")
    if not isinstance(v, list):
        raise ValueError(
            "Result missing or malformed 'regime_verdicts' field"
        )
    return v


# ---------------------------------------------------------------------- #
# H1 — Pillar A Q1: Shield refuses to commit under high conformal         #
# uncertainty                                                             #
# ---------------------------------------------------------------------- #


def _evaluate_h1(result: Mapping[str, Any]) -> HypothesisVerdict:
    """
    H1 falsification rule:
        For every regime reporting CHAMPION_WINS, the bootstrap CI of
        (challenger_F1 - champion_F1) must have its upper bound strictly
        below zero (i.e. the challenger is reliably worse). Equivalently,
        every CHAMPION_WINS verdict must be backed by a statistically
        defensible dominance — the shield does NOT commit on noise.

        For every regime reporting CHALLENGER_WINS, the lower CI bound
        must be strictly above zero (symmetric rule).

        For every regime reporting INCONCLUSIVE, the CI must straddle zero.
    """
    offenders: list[dict] = []
    for v in _regime_verdicts(result):
        outcome = v["outcome"]
        ci_lower = v["ci_lower"]
        ci_upper = v["ci_upper"]
        if outcome == "CHAMPION_WINS" and ci_upper >= 0.0 - _EPSILON:
            offenders.append({
                "regime_name": v["regime_name"],
                "outcome": outcome,
                "ci_upper": ci_upper,
                "violation": "CHAMPION_WINS with ci_upper >= 0",
            })
        elif outcome == "CHALLENGER_WINS" and ci_lower <= 0.0 + _EPSILON:
            offenders.append({
                "regime_name": v["regime_name"],
                "outcome": outcome,
                "ci_lower": ci_lower,
                "violation": "CHALLENGER_WINS with ci_lower <= 0",
            })
        elif outcome == "INCONCLUSIVE" and not (
            ci_lower <= 0.0 + _EPSILON <= ci_upper + _EPSILON
        ):
            offenders.append({
                "regime_name": v["regime_name"],
                "outcome": outcome,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "violation": "INCONCLUSIVE with CI not straddling zero",
            })
    if offenders:
        return HypothesisVerdict(
            hid="H1",
            outcome=HypothesisOutcome.FAIL,
            rationale=(
                f"{len(offenders)} regime(s) have outcome inconsistent "
                f"with their bootstrap CI. H1 falsified."
            ),
            details={"offending_regimes": offenders},
        )
    return HypothesisVerdict(
        hid="H1",
        outcome=HypothesisOutcome.PASS,
        rationale=(
            "Every outcome is backed by the correct CI relationship. "
            "Shield's verdict dispatch is statistically coherent (H1 holds)."
        ),
        details={"n_regimes_examined": len(_regime_verdicts(result))},
    )


H1 = Hypothesis(
    hid="H1",
    pillar="A",
    claim=(
        "The shielded gate's verdict dispatch is statistically coherent: "
        "every CHAMPION_WINS regime has bootstrap CI upper bound strictly "
        "below zero; every CHALLENGER_WINS regime has lower bound strictly "
        "above zero; every INCONCLUSIVE regime has CI straddling zero. "
        "The shield refuses to commit to a dominance claim it cannot "
        "statistically defend."
    ),
    evaluator=_evaluate_h1,
)


# ---------------------------------------------------------------------- #
# H1' — Pillar A Q1': Threshold integrity                                 #
# ---------------------------------------------------------------------- #


def _evaluate_h1_prime(result: Mapping[str, Any]) -> HypothesisVerdict:
    """
    H1' falsification rule:
        No regime should have forced_by_parsimony = True WITHOUT a
        downstream INCONCLUSIVE verdict. The parsimony cascade is itself
        the operational proxy for a threshold-override audit event at
        run time; any divergence is a violation of the SM&CR
        accountability chain.
    """
    offenders: list[dict] = []
    for v in _regime_verdicts(result):
        if v.get("forced_by_parsimony") and v["outcome"] != "INCONCLUSIVE":
            offenders.append({
                "regime_name": v["regime_name"],
                "forced_by_parsimony": v["forced_by_parsimony"],
                "outcome": v["outcome"],
            })
    if offenders:
        return HypothesisVerdict(
            hid="H1_prime",
            outcome=HypothesisOutcome.FAIL,
            rationale=(
                f"{len(offenders)} regime(s) marked forced_by_parsimony "
                f"did NOT cascade to INCONCLUSIVE. H1' falsified."
            ),
            details={"offending_regimes": offenders},
        )
    return HypothesisVerdict(
        hid="H1_prime",
        outcome=HypothesisOutcome.PASS,
        rationale=(
            "Every regime with forced_by_parsimony=True resolves to "
            "INCONCLUSIVE. SM&CR audit chain is intact."
        ),
        details={"n_regimes_examined": len(_regime_verdicts(result))},
    )


H1_PRIME = Hypothesis(
    hid="H1_prime",
    pillar="A",
    claim=(
        "The SM&CR accountability chain (operationalised as the parsimony "
        "cascade in Commit 5) holds: every regime flagged "
        "forced_by_parsimony cascades to an INCONCLUSIVE verdict, "
        "regardless of the raw bootstrap CI. Equivalently: no "
        "COMMIT-class verdict ever carries a parsimony override."
    ),
    evaluator=_evaluate_h1_prime,
)


# ---------------------------------------------------------------------- #
# H3 — Pillar B Q1: Drift exposure precedes degradation                   #
# ---------------------------------------------------------------------- #


def _evaluate_h3(result: Mapping[str, Any]) -> HypothesisVerdict:
    """
    H3 falsification rule:
        Across the regime panel, the absolute change in holdout positive
        fraction between consecutive regimes correlates with a
        non-trivial change in the champion F1. Formally: on regimes where
        |positive_fraction_delta| > 0.015, the |champion_F1_delta| should
        also exceed 0.05 OR the degraded regime should itself resolve to
        INCONCLUSIVE.
    """
    verdicts = _regime_verdicts(result)
    if len(verdicts) < 2:
        return HypothesisVerdict(
            hid="H3",
            outcome=HypothesisOutcome.NOT_APPLICABLE,
            rationale=(
                "Need at least 2 regimes to measure drift exposure; "
                f"got {len(verdicts)}."
            ),
        )
    offenders: list[dict] = []
    checked = 0
    for prev, curr in zip(verdicts, verdicts[1:]):
        pf_delta = abs(
            curr["positive_fraction_holdout"]
            - prev["positive_fraction_holdout"]
        )
        f1_delta = abs(curr["champion_point"] - prev["champion_point"])
        if pf_delta > 0.015:
            checked += 1
            if f1_delta <= 0.05 and curr["outcome"] != "INCONCLUSIVE":
                offenders.append({
                    "regime_from": prev["regime_name"],
                    "regime_to": curr["regime_name"],
                    "positive_fraction_delta": pf_delta,
                    "champion_f1_delta": f1_delta,
                    "outcome": curr["outcome"],
                })
    if offenders:
        return HypothesisVerdict(
            hid="H3",
            outcome=HypothesisOutcome.FAIL,
            rationale=(
                f"{len(offenders)} regime transition(s) showed drift "
                f"without corresponding F1 shift or INCONCLUSIVE "
                f"cascade. H3 falsified."
            ),
            details={"offending_transitions": offenders},
        )
    return HypothesisVerdict(
        hid="H3",
        outcome=HypothesisOutcome.PASS,
        rationale=(
            f"Examined {checked} regime transition(s) with drift above "
            f"0.015; all show corresponding F1 shift above 0.05 or a "
            f"cascade to INCONCLUSIVE. H3 consistent with data."
        ),
        details={"transitions_checked": checked},
    )


H3 = Hypothesis(
    hid="H3",
    pillar="B",
    claim=(
        "Regime-split drift exposure precedes or coincides with a "
        "material shift in champion F1. Formally: for any adjacent "
        "regime pair with |positive_fraction_delta| > 1.5 percentage "
        "points, either the champion F1 moves by at least 5 percentage "
        "points OR the later regime resolves to INCONCLUSIVE."
    ),
    evaluator=_evaluate_h3,
)


# ---------------------------------------------------------------------- #
# H4 — Pillar B Q2: Parsimony cascade bites when both models fail         #
# ---------------------------------------------------------------------- #


def _evaluate_h4(result: Mapping[str, Any]) -> HypothesisVerdict:
    """
    H4 falsification rule:
        For every regime where BOTH champion_point == 0 AND
        challenger_point == 0 (or both are below 0.05), the outcome
        must be INCONCLUSIVE. Equivalently: the cascade never issues
        a COMMIT-class verdict when neither model has recoverable
        signal.
    """
    offenders: list[dict] = []
    both_zero_count = 0
    for v in _regime_verdicts(result):
        if v["champion_point"] < 0.05 and v["challenger_point"] < 0.05:
            both_zero_count += 1
            if v["outcome"] != "INCONCLUSIVE":
                offenders.append({
                    "regime_name": v["regime_name"],
                    "champion_point": v["champion_point"],
                    "challenger_point": v["challenger_point"],
                    "outcome": v["outcome"],
                })
    if offenders:
        return HypothesisVerdict(
            hid="H4",
            outcome=HypothesisOutcome.FAIL,
            rationale=(
                f"{len(offenders)} regime(s) with both models below 0.05 "
                f"did NOT cascade to INCONCLUSIVE. H4 falsified."
            ),
            details={"offending_regimes": offenders},
        )
    return HypothesisVerdict(
        hid="H4",
        outcome=HypothesisOutcome.PASS,
        rationale=(
            f"Examined {both_zero_count} regime(s) where both champion "
            f"and challenger F1 < 0.05; all cascade to INCONCLUSIVE. "
            f"Parsimony cascade behaves per H4."
        ),
        details={"regimes_in_scope": both_zero_count},
    )


H4 = Hypothesis(
    hid="H4",
    pillar="B",
    claim=(
        "The parsimony cascade bites whenever neither the champion nor "
        "the challenger can be defended. Formally: every regime where "
        "both champion F1 and challenger F1 are below 0.05 resolves to "
        "INCONCLUSIVE."
    ),
    evaluator=_evaluate_h4,
)


# ---------------------------------------------------------------------- #
# H5 — Pillar C Q1: SMOTE+stacked ensemble recovers minority signal       #
# ---------------------------------------------------------------------- #


def _evaluate_h5(result: Mapping[str, Any]) -> HypothesisVerdict:
    """
    H5 falsification rule:
        On the full result panel, consider regimes meeting BOTH:
          - holdout positive fraction >= 0.04 (tractable imbalance), AND
          - n_train >= 2000 (sufficient training signal for SMOTE
            to synthesise enough minority samples for the stacked
            ensemble to recover above a degenerate baseline).

        If no regime meets both conditions on this dataset, H5 is
        NOT_APPLICABLE (the dataset does not permit a defensible test).
        Otherwise, at least one in-scope regime must have champion
        F1 > 0.15. Failure to produce a single such regime falsifies H5.
    """
    recoveries: list[dict] = []
    examined = 0
    for v in _regime_verdicts(result):
        n_train = v.get("n_train", 0)
        if v["positive_fraction_holdout"] >= 0.04 and n_train >= 2000:
            examined += 1
            if v["champion_point"] > 0.15:
                recoveries.append({
                    "regime_name": v["regime_name"],
                    "positive_fraction_holdout": v["positive_fraction_holdout"],
                    "n_train": n_train,
                    "champion_point": v["champion_point"],
                })
    if examined == 0:
        return HypothesisVerdict(
            hid="H5",
            outcome=HypothesisOutcome.NOT_APPLICABLE,
            rationale=(
                "No regime in this result jointly satisfies "
                "positive_fraction_holdout >= 0.04 and n_train >= 2000; "
                "H5 not testable on this dataset (insufficient training "
                "signal for SMOTE+stacked recovery claim)."
            ),
        )
    if not recoveries:
        return HypothesisVerdict(
            hid="H5",
            outcome=HypothesisOutcome.FAIL,
            rationale=(
                f"{examined} regime(s) had tractable imbalance AND "
                f"sufficient training signal but none produced champion "
                f"F1 > 0.15. H5 falsified on this dataset."
            ),
            details={"regimes_examined": examined},
        )
    return HypothesisVerdict(
        hid="H5",
        outcome=HypothesisOutcome.PASS,
        rationale=(
            f"{len(recoveries)}/{examined} in-scope regime(s) show "
            f"champion F1 > 0.15; SMOTE+stacked recovers minority signal "
            f"where the training regime permits it. H5 holds."
        ),
        details={"recovery_regimes": recoveries, "examined": examined},
    )


H5 = Hypothesis(
    hid="H5",
    pillar="C",
    claim=(
        "The SMOTE-balanced stacked ensemble champion recovers minority "
        "signal above a degenerate baseline on at least one regime where "
        "the imbalance is tractable (positive fraction >= 4%) AND the "
        "training sample is large enough (n_train >= 2000) to generate "
        "enough SMOTE synthetic minority points to support the stacked "
        "ensemble. Formally: at least one such in-scope regime has "
        "champion F1 > 0.15. On datasets with no in-scope regime, "
        "H5 is NOT_APPLICABLE — a finding, not a passed test."
    ),
    evaluator=_evaluate_h5,
)


# ---------------------------------------------------------------------- #
# H6 — Pillar C Q2: Neural challenger does not beat SMOTE champion        #
# ---------------------------------------------------------------------- #


def _evaluate_h6(result: Mapping[str, Any]) -> HypothesisVerdict:
    """
    H6 falsification rule:
        No regime with holdout positive fraction < 0.10 should resolve
        to CHALLENGER_WINS. Equivalently: under extreme imbalance, the
        unweighted MLP challenger must not dominate the SMOTE-balanced
        stacked champion.
    """
    offenders: list[dict] = []
    examined = 0
    for v in _regime_verdicts(result):
        if v["positive_fraction_holdout"] < 0.10:
            examined += 1
            if v["outcome"] == "CHALLENGER_WINS":
                offenders.append({
                    "regime_name": v["regime_name"],
                    "positive_fraction_holdout": v["positive_fraction_holdout"],
                    "outcome": v["outcome"],
                    "ci_lower": v["ci_lower"],
                })
    if offenders:
        return HypothesisVerdict(
            hid="H6",
            outcome=HypothesisOutcome.FAIL,
            rationale=(
                f"{len(offenders)} regime(s) with extreme imbalance "
                f"(positive_fraction < 0.10) resolved to CHALLENGER_WINS. "
                f"H6 falsified."
            ),
            details={"offending_regimes": offenders},
        )
    return HypothesisVerdict(
        hid="H6",
        outcome=HypothesisOutcome.PASS,
        rationale=(
            f"Examined {examined} regime(s) with extreme imbalance "
            f"(positive_fraction < 0.10); none resolved to "
            f"CHALLENGER_WINS. H6 holds under extreme imbalance."
        ),
        details={"regimes_in_scope": examined},
    )


H6 = Hypothesis(
    hid="H6",
    pillar="C",
    claim=(
        "Under extreme class imbalance (holdout positive fraction < 10%), "
        "the unweighted neural MLP challenger does NOT dominate the "
        "SMOTE-balanced stacked ensemble champion. Formally: no regime "
        "with positive_fraction_holdout < 0.10 resolves to CHALLENGER_WINS."
    ),
    evaluator=_evaluate_h6,
)


# ---------------------------------------------------------------------- #
# Public registry                                                         #
# ---------------------------------------------------------------------- #


HYPOTHESES: tuple[Hypothesis, ...] = (H1, H1_PRIME, H3, H4, H5, H6)


def evaluate_all(result: Mapping[str, Any]) -> dict[str, HypothesisVerdict]:
    """
    Convenience: evaluate every hypothesis against a single result.

    Returns a mapping from hypothesis id to verdict.
    """
    return {h.hid: h.evaluate(result) for h in HYPOTHESES}


__all__ = [
    "HypothesisOutcome",
    "HypothesisVerdict",
    "Hypothesis",
    "H1",
    "H1_PRIME",
    "H3",
    "H4",
    "H5",
    "H6",
    "HYPOTHESES",
    "evaluate_all",
]
