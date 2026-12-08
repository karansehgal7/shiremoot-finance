"""
Unit tests for scripts/demo_shielded_qmdp.py (Slice 10.5 Workstream 5).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Make the scripts directory importable for test access
_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

import demo_shielded_qmdp as demo  # noqa: E402

from shiremoot_finance.hypotheses import (  # noqa: E402
    HypothesisOutcome,
    HypothesisVerdict,
)


# ------------------------------------------------------------------------- #
# Fixtures                                                                  #
# ------------------------------------------------------------------------- #


_FIXTURES_DIR = (
    Path(__file__).resolve().parents[1] / "integration" / "fixtures"
)


@pytest.fixture
def busn_result() -> dict:
    with (_FIXTURES_DIR / "reference_busn9860.json").open(
        "r", encoding="utf-8"
    ) as f:
        return json.load(f)


@pytest.fixture
def polish_result() -> dict:
    with (_FIXTURES_DIR / "reference_polish.json").open(
        "r", encoding="utf-8"
    ) as f:
        return json.load(f)


# ========================================================================= #
# Group 1 - Argument parser                                                 #
# ========================================================================= #


class TestArgumentParser:
    def test_parser_default(self) -> None:
        args = demo.build_parser().parse_args([])
        assert args.dataset == "both"
        assert args.reference_only is False

    def test_parser_dataset_busn(self) -> None:
        args = demo.build_parser().parse_args(["--dataset", "busn9860"])
        assert args.dataset == "busn9860"

    def test_parser_dataset_polish(self) -> None:
        args = demo.build_parser().parse_args(["--dataset", "polish"])
        assert args.dataset == "polish"

    def test_parser_reference_only_flag(self) -> None:
        args = demo.build_parser().parse_args(["--reference-only"])
        assert args.reference_only is True

    def test_parser_invalid_dataset_rejected(self) -> None:
        with pytest.raises(SystemExit):
            demo.build_parser().parse_args(["--dataset", "bogus"])


# ========================================================================= #
# Group 2 - load_result                                                     #
# ========================================================================= #


class TestLoadResult:
    def test_load_busn_reference_returns_three_regimes(self) -> None:
        result, source = demo.load_result(
            "busn9860", reference_only=True
        )
        assert "regime_verdicts" in result
        assert len(result["regime_verdicts"]) == 3
        assert "reference_busn9860.json" in source

    def test_load_polish_reference_returns_five_horizons(self) -> None:
        result, source = demo.load_result(
            "polish", reference_only=True
        )
        assert "regime_verdicts" in result
        assert len(result["regime_verdicts"]) == 5
        assert "reference_polish.json" in source

    def test_load_result_missing_fixture_raises_file_not_found(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(demo, "_FIXTURES_DIR", tmp_path / "fixtures")
        monkeypatch.setattr(demo, "_ARTIFACTS_DIR", tmp_path / "artifacts")
        with pytest.raises(FileNotFoundError):
            demo.load_result("busn9860", reference_only=True)


# ========================================================================= #
# Group 3 - format_verdict_row                                              #
# ========================================================================= #


class TestFormatVerdictRow:
    def test_matching_verdict_row_marks_pass(self) -> None:
        v = HypothesisVerdict(
            hid="H1",
            outcome=HypothesisOutcome.PASS,
            rationale="Everything checks out.",
        )
        row = demo.format_verdict_row("H1", v, HypothesisOutcome.PASS)
        assert "H1" in row
        assert "PASS" in row
        assert ("✓" in row) or (row.count("PASS") >= 2)

    def test_mismatching_verdict_row_marks_fail(self) -> None:
        v = HypothesisVerdict(
            hid="H1",
            outcome=HypothesisOutcome.FAIL,
            rationale="Something broke.",
        )
        row = demo.format_verdict_row("H1", v, HypothesisOutcome.PASS)
        assert ("✗" in row) or ("FAIL" in row)

    def test_long_rationale_is_truncated(self) -> None:
        long_text = "x" * 200
        v = HypothesisVerdict(
            hid="H1",
            outcome=HypothesisOutcome.PASS,
            rationale=long_text,
        )
        row = demo.format_verdict_row("H1", v, HypothesisOutcome.PASS)
        assert "..." in row
        assert len(row) < 150


# ========================================================================= #
# Group 4 - print_dataset_section                                           #
# ========================================================================= #


class TestPrintDatasetSection:
    def test_busn_section_all_six_match_expected(
        self, busn_result, capsys
    ) -> None:
        n_matches, n_total = demo.print_dataset_section(
            "busn9860",
            busn_result,
            "tests/integration/fixtures/reference_busn9860.json",
        )
        out = capsys.readouterr().out
        assert "BUSN9860" in out
        assert "H1" in out
        assert "H6" in out
        assert n_total == 6
        assert n_matches == 6

    def test_polish_section_all_six_match_expected(
        self, polish_result, capsys
    ) -> None:
        n_matches, n_total = demo.print_dataset_section(
            "polish",
            polish_result,
            "tests/integration/fixtures/reference_polish.json",
        )
        assert n_total == 6
        assert n_matches == 6


# ========================================================================= #
# Group 5 - End-to-end main()                                               #
# ========================================================================= #


class TestMainEndToEnd:
    def test_main_reference_only_both_datasets_exits_zero(
        self, capsys
    ) -> None:
        exit_code = demo.main(["--reference-only", "--dataset", "both"])
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "BUSN9860" in out
        assert "POLISH" in out
        assert "12/12" in out

    def test_main_reference_only_busn_only_exits_zero(self, capsys) -> None:
        exit_code = demo.main(["--reference-only", "--dataset", "busn9860"])
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "BUSN9860" in out
        assert "POLISH" not in out
        assert "6/6" in out

    def test_main_reference_only_polish_only_exits_zero(
        self, capsys
    ) -> None:
        exit_code = demo.main(["--reference-only", "--dataset", "polish"])
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "POLISH" in out
        assert "BUSN9860" not in out

    def test_main_returns_two_when_fixture_missing(
        self, tmp_path, monkeypatch, capsys
    ) -> None:
        monkeypatch.setattr(demo, "_FIXTURES_DIR", tmp_path / "fixtures")
        monkeypatch.setattr(demo, "_ARTIFACTS_DIR", tmp_path / "artifacts")
        exit_code = demo.main(
            ["--reference-only", "--dataset", "busn9860"]
        )
        assert exit_code == 2
        assert "ERROR" in capsys.readouterr().out
