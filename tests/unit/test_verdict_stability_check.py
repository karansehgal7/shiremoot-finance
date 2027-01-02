"""Unit tests for scripts/verdict_stability_check.py aggregation + output logic."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verdict_stability_check import (  # noqa: E402
    PerSeedResult,
    _parse_csv_ints,
    _parse_csv_strs,
    aggregate_verdicts,
    write_aggregate_json,
    write_markdown_report,
)
from shiremoot_finance.hypotheses import (  # noqa: E402
    HYPOTHESES,
    HypothesisOutcome,
    HypothesisVerdict,
)


def _make_verdicts(outcome: HypothesisOutcome) -> dict[str, HypothesisVerdict]:
    """Helper: build a dict of hid -> verdict with the same outcome for each."""
    return {
        h.hid: HypothesisVerdict(
            hid=h.hid,
            outcome=outcome,
            rationale="test fixture",
            details={},
        )
        for h in HYPOTHESES
    }


def _make_per_seed_results(
    dataset: str,
    seed_outcome_pairs: list[tuple[int, HypothesisOutcome]],
) -> list[PerSeedResult]:
    return [
        PerSeedResult(
            dataset=dataset,
            seed=seed,
            run_digest=f"digest_{seed}",
            verdicts=_make_verdicts(outcome),
        )
        for seed, outcome in seed_outcome_pairs
    ]


class TestAggregateVerdicts:
    def test_unanimous_pass_across_five_seeds(self) -> None:
        per_seed = _make_per_seed_results(
            "busn9860",
            [
                (20261228, HypothesisOutcome.PASS),
                (20261229, HypothesisOutcome.PASS),
                (20261230, HypothesisOutcome.PASS),
                (20261231, HypothesisOutcome.PASS),
                (20270101, HypothesisOutcome.PASS),
            ],
        )
        agg = aggregate_verdicts(per_seed)
        assert set(agg.keys()) == {h.hid for h in HYPOTHESES}
        for hid, info in agg.items():
            assert info["unanimous"] is True, hid
            assert info["unanimous_outcome"] == "PASS", hid
            assert info["outcomes"] == {"PASS": 5}, hid
            assert info["n_seeds"] == 5, hid

    def test_mixed_outcomes_flag_nonunanimous(self) -> None:
        per_seed = _make_per_seed_results(
            "polish",
            [
                (20261228, HypothesisOutcome.PASS),
                (20261229, HypothesisOutcome.PASS),
                (20261230, HypothesisOutcome.PASS),
                (20261231, HypothesisOutcome.FAIL),
                (20270101, HypothesisOutcome.FAIL),
            ],
        )
        agg = aggregate_verdicts(per_seed)
        for hid, info in agg.items():
            assert info["unanimous"] is False, hid
            assert info["unanimous_outcome"] is None, hid
            assert info["outcomes"]["PASS"] == 3, hid
            assert info["outcomes"]["FAIL"] == 2, hid
            assert info["n_seeds"] == 5, hid

    def test_includes_not_applicable(self) -> None:
        per_seed = _make_per_seed_results(
            "busn9860",
            [
                (20261228, HypothesisOutcome.NOT_APPLICABLE),
                (20261229, HypothesisOutcome.NOT_APPLICABLE),
                (20261230, HypothesisOutcome.NOT_APPLICABLE),
            ],
        )
        agg = aggregate_verdicts(per_seed)
        for hid, info in agg.items():
            assert info["unanimous"] is True
            assert info["unanimous_outcome"] == "NOT_APPLICABLE"
            assert info["outcomes"] == {"NOT_APPLICABLE": 3}

    def test_empty_seed_list_yields_non_unanimous(self) -> None:
        agg = aggregate_verdicts([])
        for hid, info in agg.items():
            assert info["n_seeds"] == 0
            assert info["outcomes"] == {}
            assert info["unanimous"] is False
            assert info["unanimous_outcome"] is None


class TestWriteAggregateJson:
    def test_schema_contains_required_keys(self, tmp_path: Path) -> None:
        per_seed = _make_per_seed_results(
            "busn9860",
            [
                (20261228, HypothesisOutcome.PASS),
                (20261229, HypothesisOutcome.PASS),
            ],
        )
        agg = aggregate_verdicts(per_seed)
        out = tmp_path / "out.json"
        write_aggregate_json("busn9860", per_seed, agg, out)

        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["dataset"] == "busn9860"
        assert data["n_seeds"] == 2
        assert data["seeds"] == [20261228, 20261229]
        assert data["per_seed_digests"] == {
            "20261228": "digest_20261228",
            "20261229": "digest_20261229",
        }
        assert set(data["per_seed_verdicts"].keys()) == {"20261228", "20261229"}
        assert set(data["aggregate_stability"].keys()) == {h.hid for h in HYPOTHESES}
        assert "generated_at" in data

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        per_seed = _make_per_seed_results("polish", [(20261228, HypothesisOutcome.PASS)])
        agg = aggregate_verdicts(per_seed)
        nested = tmp_path / "does" / "not" / "exist" / "out.json"
        write_aggregate_json("polish", per_seed, agg, nested)
        assert nested.exists()


class TestWriteMarkdownReport:
    def test_contains_every_hypothesis_id(self, tmp_path: Path) -> None:
        per_seed = _make_per_seed_results(
            "busn9860",
            [
                (20261228, HypothesisOutcome.PASS),
                (20261229, HypothesisOutcome.PASS),
            ],
        )
        agg = aggregate_verdicts(per_seed)
        out = tmp_path / "report.md"
        write_markdown_report({"busn9860": agg}, {"busn9860": per_seed}, out)
        content = out.read_text(encoding="utf-8")
        for h in HYPOTHESES:
            assert h.hid in content, f"Missing {h.hid} in report"
        assert "## Summary" in content
        assert "## Per-hypothesis verdict distribution" in content
        assert "## Verdict" in content

    def test_unanimous_message_when_all_stable(self, tmp_path: Path) -> None:
        per_seed = _make_per_seed_results("busn9860", [(20261228, HypothesisOutcome.PASS)])
        agg = aggregate_verdicts(per_seed)
        out = tmp_path / "report.md"
        write_markdown_report({"busn9860": agg}, {"busn9860": per_seed}, out)
        content = out.read_text(encoding="utf-8")
        assert "unanimous across all seeds" in content
        assert "seed-invariant" in content

    def test_variation_message_when_unstable(self, tmp_path: Path) -> None:
        per_seed = _make_per_seed_results(
            "polish",
            [
                (20261228, HypothesisOutcome.PASS),
                (20261229, HypothesisOutcome.FAIL),
            ],
        )
        agg = aggregate_verdicts(per_seed)
        out = tmp_path / "report.md"
        write_markdown_report({"polish": agg}, {"polish": per_seed}, out)
        content = out.read_text(encoding="utf-8")
        assert "verdict variation" in content
        assert "reviewer response" in content

    def test_short_run_digest_rendering(self, tmp_path: Path) -> None:
        per_seed = _make_per_seed_results("busn9860", [(20261228, HypothesisOutcome.PASS)])
        agg = aggregate_verdicts(per_seed)
        out = tmp_path / "report.md"
        write_markdown_report({"busn9860": agg}, {"busn9860": per_seed}, out)
        content = out.read_text(encoding="utf-8")
        assert "`digest_20261" in content


class TestCsvParsers:
    def test_parse_csv_ints_basic(self) -> None:
        assert _parse_csv_ints("1,2,3") == [1, 2, 3]

    def test_parse_csv_ints_whitespace_and_empties(self) -> None:
        assert _parse_csv_ints(" 20261228 , 20261229 , ") == [
            20261228,
            20261229,
        ]

    def test_parse_csv_strs_basic(self) -> None:
        assert _parse_csv_strs("busn9860,polish") == ["busn9860", "polish"]

    def test_parse_csv_strs_whitespace_and_empties(self) -> None:
        assert _parse_csv_strs(" busn9860 , , polish ") == [
            "busn9860",
            "polish",
        ]
