"""
Shiremoot Finance - Shielded Q-MDP end-to-end reproducibility demo
(Slice 10.5 Workstream 5).

Gives reviewers a single-command way to validate the H1-H6 falsifiable
hypotheses in the published paper against the committed reference snapshots
(or local empirical artefacts if present).

Usage:
    # Default: read artifacts/empirical_results_*.json if present,
    # fall back to committed reference fixtures
    python scripts/demo_shielded_qmdp.py

    # Force reference fixtures only (ignore artifacts/)
    python scripts/demo_shielded_qmdp.py --reference-only

    # Target one dataset only
    python scripts/demo_shielded_qmdp.py --dataset busn9860
    python scripts/demo_shielded_qmdp.py --dataset polish

Exit codes:
    0  All H1-H6 verdicts match the paper's published findings
    1  One or more hypotheses regressed (potential architectural break)
    2  Required artefact or fixture file missing
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from shiremoot_finance.hypotheses import (
    HypothesisOutcome,
    HypothesisVerdict,
    evaluate_all,
)

# ------------------------------------------------------------------------- #
# Paths                                                                     #
# ------------------------------------------------------------------------- #

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ARTIFACTS_DIR = _REPO_ROOT / "artifacts"
_FIXTURES_DIR = _REPO_ROOT / "tests" / "integration" / "fixtures"


# ------------------------------------------------------------------------- #
# Expected per-dataset outcomes                                             #
#                                                                           #
# These are the ground-truth verdicts the paper CLAIMS. The demo validates  #
# that H1-H6 evaluators reproduce them against the committed snapshots.     #
# A mismatch here is either:                                                #
#   (a) a regression in the hypothesis evaluators                           #
#   (b) a reference-snapshot drift that needs re-approval                   #
# ------------------------------------------------------------------------- #

EXPECTED_OUTCOMES: dict[str, dict[str, HypothesisOutcome]] = {
    "busn9860": {
        "H1": HypothesisOutcome.PASS,
        "H1_prime": HypothesisOutcome.PASS,
        "H3": HypothesisOutcome.PASS,
        "H4": HypothesisOutcome.PASS,
        "H5": HypothesisOutcome.NOT_APPLICABLE,  # n_train = 1363 everywhere
        "H6": HypothesisOutcome.PASS,
    },
    "polish": {
        "H1": HypothesisOutcome.PASS,
        "H1_prime": HypothesisOutcome.PASS,
        "H3": HypothesisOutcome.PASS,
        "H4": HypothesisOutcome.PASS,
        "H5": HypothesisOutcome.PASS,  # year_4 + year_5 recoveries
        "H6": HypothesisOutcome.PASS,
    },
}


# ------------------------------------------------------------------------- #
# Loading                                                                   #
# ------------------------------------------------------------------------- #


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_result(
    dataset: str,
    *,
    reference_only: bool = False,
) -> tuple[dict[str, Any], str]:
    """
    Load the empirical run result for `dataset` ("busn9860" or "polish").

    Preference:
      1. If reference_only, read tests/integration/fixtures/reference_<ds>.json
      2. Otherwise, try artifacts/empirical_results_<ds>.json
      3. Fall back to the reference fixture

    Returns (result_dict, source_path_str_relative_to_repo_root).
    """
    ref_path = _FIXTURES_DIR / f"reference_{dataset}.json"
    art_path = _ARTIFACTS_DIR / f"empirical_results_{dataset}.json"

    if reference_only:
        if not ref_path.exists():
            raise FileNotFoundError(
                f"Reference fixture missing: {ref_path}. "
                f"Expected to be committed in the repo."
            )
        return _load_json(ref_path), str(ref_path.relative_to(_REPO_ROOT))

    if art_path.exists():
        return _load_json(art_path), str(art_path.relative_to(_REPO_ROOT))

    if ref_path.exists():
        return _load_json(ref_path), str(ref_path.relative_to(_REPO_ROOT))

    raise FileNotFoundError(
        f"Neither {art_path} nor {ref_path} exists; cannot evaluate "
        f"dataset {dataset!r}."
    )


# ------------------------------------------------------------------------- #
# Pretty-printing                                                           #
# ------------------------------------------------------------------------- #


def _supports_unicode() -> bool:
    enc = sys.stdout.encoding or ""
    return "utf" in enc.lower()


def format_verdict_row(
    hid: str,
    verdict: HypothesisVerdict,
    expected: HypothesisOutcome,
) -> str:
    """One-line table row: Hyp | Actual | Expected | Match | Rationale."""
    actual_str = verdict.outcome.value
    expected_str = expected.value

    if verdict.outcome == expected:
        marker = "PASS" if not _supports_unicode() else "✓"
    else:
        marker = "FAIL" if not _supports_unicode() else "✗"

    rationale = verdict.rationale
    if len(rationale) > 55:
        rationale = rationale[:55] + "..."

    return (
        f"  {hid:<10} {actual_str:<16} {expected_str:<16} "
        f"{marker:<5} {rationale}"
    )


def print_dataset_section(
    dataset: str,
    result: dict[str, Any],
    source: str,
) -> tuple[int, int]:
    """
    Print the full dataset section with H1-H6 table.

    Returns (n_matches, n_hypotheses) for aggregation.
    """
    print()
    print("=" * 78)
    print(f"  DATASET: {dataset.upper()}")
    print(f"  Source:  {source}")
    run_digest = str(result.get("run_digest", "<unknown>"))
    print(f"  Run digest: {run_digest[:16]}...")
    print(f"  Regimes: {len(result.get('regime_verdicts', []))}")
    print("=" * 78)
    print()
    print(
        f"  {'Hyp.':<10} {'Actual':<16} {'Expected':<16} "
        f"{'Match':<5} {'Rationale (short)'}"
    )
    print(
        f"  {'-' * 10} {'-' * 16} {'-' * 16} {'-' * 5} {'-' * 30}"
    )

    verdicts = evaluate_all(result)
    expected = EXPECTED_OUTCOMES[dataset]

    n_matches = 0
    for hid in ["H1", "H1_prime", "H3", "H4", "H5", "H6"]:
        v = verdicts[hid]
        e = expected[hid]
        print(format_verdict_row(hid, v, e))
        if v.outcome == e:
            n_matches += 1

    print()
    return n_matches, len(expected)


# ------------------------------------------------------------------------- #
# CLI entry point                                                           #
# ------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="demo_shielded_qmdp",
        description=(
            "End-to-end reproducibility demo for the Shielded Q-MDP paper. "
            "Validates H1-H6 falsifiable hypotheses against shipped reference "
            "snapshots or local empirical artefacts."
        ),
    )
    p.add_argument(
        "--dataset",
        choices=["busn9860", "polish", "both"],
        default="both",
        help="Which dataset to evaluate (default: both).",
    )
    p.add_argument(
        "--reference-only",
        action="store_true",
        help=(
            "Use committed reference fixtures only; ignore any local "
            "artifacts/empirical_results_*.json files."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    datasets = ["busn9860", "polish"] if args.dataset == "both" else [args.dataset]

    print()
    print("#" * 78)
    print("#  SHIELDED Q-MDP - END-TO-END REPRODUCIBILITY DEMO")
    print("#  Paper: Shielded Q-MDP: Uncertainty-Gated Handback")
    print("#         with Tamper-Evident Audit Trails for Agentic AI")
    print("#         under PRA SS1/23")
    print("#  Repo:  https://github.com/karansehgal7/shiremoot-finance")
    print("#" * 78)

    total_matches = 0
    total_hypotheses = 0

    try:
        for ds in datasets:
            result, source = load_result(ds, reference_only=args.reference_only)
            m, n = print_dataset_section(ds, result, source)
            total_matches += m
            total_hypotheses += n
    except FileNotFoundError as e:
        print()
        print(f"  ERROR: {e}")
        print()
        return 2

    print("=" * 78)
    print(
        f"  TOTAL: {total_matches}/{total_hypotheses} hypotheses match "
        f"expected outcomes"
    )
    print("=" * 78)
    print()

    if total_matches < total_hypotheses:
        print("  WARNING: Some hypotheses did not match expected outcomes.")
        print("  Check the Rationale column above for the offending cases.")
        print()
        return 1

    print("  All H1-H6 verdicts match the paper's published findings.")
    print("  The shield fires where it should.")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
