"""
Multi-seed verdict-stability check for the Shielded Q-MDP H1-H6 suite.

Re-runs the empirical pipeline across N independent RNG seeds and aggregates
the per-hypothesis verdict distribution. The purpose is to demonstrate that
the published H1-H6 verdicts are stable across seed choice — i.e. that the
reported outcomes are not cherry-picked from a single favourable RNG
realisation.

Usage (from repo root):

    # Full run — both datasets, default 5 seeds, 1000 bootstrap replicates
    python scripts/verdict_stability_check.py

    # Single dataset (faster)
    python scripts/verdict_stability_check.py --datasets busn9860

    # Custom seed list
    python scripts/verdict_stability_check.py --seeds 20261228,20261229,20270101

    # Faster bootstrap (still valid 95% CI, shorter runtime)
    python scripts/verdict_stability_check.py --n-boot 500

Default seeds:     20261228, 20261229, 20261230, 20261231, 20270101
Default datasets:  busn9860, polish
Default n-boot:    1000

Outputs (written to artifacts/, gitignored):

    artifacts/empirical_results_<dataset>_seed<N>.json        per-seed raw runner output
    artifacts/empirical_results_multiseed_<dataset>_<ts>.json aggregate across seeds
    artifacts/multiseed_stability_report_<ts>.md              human-readable summary

Exit codes:
    0  every hypothesis unanimous across all seeds for every dataset
    1  at least one hypothesis shows verdict variation across seeds
    2  an upstream run_empirical.py call failed (subprocess non-zero)

Runtime expectations (rough, on a mid-spec laptop CPU):
    BUSN9860 x 5 seeds:  25-50 minutes total
    Polish   x 5 seeds:  2-3 hours total

For a quick smoke test:

    python scripts/verdict_stability_check.py --datasets busn9860 \\
        --seeds 20261228,20261229 --n-boot 200
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from shiremoot_finance.hypotheses import (
    HYPOTHESES,
    HypothesisVerdict,
    evaluate_all,
)

DEFAULT_SEEDS: tuple[int, ...] = (
    20261228,
    20261229,
    20261230,
    20261231,
    20270101,
)
DEFAULT_DATASETS: tuple[str, ...] = ("busn9860", "polish")
DEFAULT_N_BOOT: int = 1000
VALID_DATASETS: frozenset[str] = frozenset({"busn9860", "polish"})


@dataclass(frozen=True)
class PerSeedResult:
    """Lightweight container for one (dataset, seed) empirical run's outcome."""

    dataset: str
    seed: int
    run_digest: str
    verdicts: dict[str, HypothesisVerdict]


def run_empirical_for_seed(
    dataset: str,
    seed: int,
    n_boot: int,
    output_path: Path,
) -> Path:
    """
    Invoke scripts/run_empirical.py as a subprocess for one (dataset, seed).

    Returns the output_path on success, raises subprocess.CalledProcessError
    on non-zero exit from the runner.
    """
    cmd = [
        sys.executable,
        "scripts/run_empirical.py",
        "--dataset",
        dataset,
        "--output",
        str(output_path),
        "--seed",
        str(seed),
        "--n-boot",
        str(n_boot),
    ]
    print(f"[seed={seed} dataset={dataset}] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return output_path


def load_result(path: Path) -> Mapping[str, Any]:
    """Load an empirical_results_*.json payload from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def aggregate_verdicts(
    per_seed: Sequence[PerSeedResult],
) -> dict[str, dict[str, Any]]:
    """
    Compute per-hypothesis verdict distribution across the supplied seeds.

    For each hypothesis id, returns:
        outcomes:           Counter-style mapping of outcome-string -> count
        unanimous:          True iff every seed produced the same outcome
        unanimous_outcome:  the shared outcome string, or None if varies
        n_seeds:            number of seeds aggregated
    """
    out: dict[str, dict[str, Any]] = {}
    hids = [h.hid for h in HYPOTHESES]
    for hid in hids:
        outcomes = [r.verdicts[hid].outcome.value for r in per_seed]
        counter = Counter(outcomes)
        unanimous = len(counter) == 1
        out[hid] = {
            "outcomes": dict(counter),
            "unanimous": unanimous,
            "unanimous_outcome": outcomes[0] if unanimous and outcomes else None,
            "n_seeds": len(per_seed),
        }
    return out


def write_aggregate_json(
    dataset: str,
    per_seed: Sequence[PerSeedResult],
    aggregate: Mapping[str, Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Serialise the per-dataset aggregate payload to JSON."""
    payload = {
        "dataset": dataset,
        "n_seeds": len(per_seed),
        "seeds": [r.seed for r in per_seed],
        "per_seed_digests": {str(r.seed): r.run_digest for r in per_seed},
        "per_seed_verdicts": {
            str(r.seed): {hid: v.outcome.value for hid, v in r.verdicts.items()} for r in per_seed
        },
        "aggregate_stability": dict(aggregate),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def write_markdown_report(
    per_dataset_aggregates: Mapping[str, Mapping[str, Mapping[str, Any]]],
    per_dataset_per_seed: Mapping[str, Sequence[PerSeedResult]],
    output_path: Path,
) -> None:
    """Write a human-readable markdown summary of the multi-seed run."""
    lines: list[str] = []
    lines.append("# Shielded Q-MDP — Multi-Seed Verdict Stability Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")

    any_unstable = False
    for ds, agg in per_dataset_aggregates.items():
        if not agg:
            continue
        first = next(iter(agg.values()))
        n_seeds = first["n_seeds"]
        n_stable = sum(1 for v in agg.values() if v["unanimous"])
        n_total = len(agg)
        suffix = (
            " — all hypotheses unanimous"
            if n_stable == n_total
            else " — verdict variation detected"
        )
        lines.append(
            f"- **{ds}**: {n_stable}/{n_total} hypotheses unanimous across {n_seeds} seeds{suffix}"
        )
        if n_stable != n_total:
            any_unstable = True
    lines.append("")

    lines.append("## Per-hypothesis verdict distribution")
    lines.append("")
    for ds, agg in per_dataset_aggregates.items():
        lines.append(f"### {ds}")
        lines.append("")
        lines.append("| Hypothesis | Seeds | Outcome distribution | Stable? |")
        lines.append("|---|---|---|---|")
        for hid, info in agg.items():
            dist = ", ".join(f"{k}: {v}" for k, v in info["outcomes"].items())
            stable = "unanimous" if info["unanimous"] else "varies"
            lines.append(f"| {hid} | {info['n_seeds']} | {dist} | {stable} |")
        lines.append("")

    lines.append("## Per-seed detail")
    lines.append("")
    for ds, seeds in per_dataset_per_seed.items():
        lines.append(f"### {ds}")
        lines.append("")
        hids = [h.hid for h in HYPOTHESES]
        header = "| Seed | run_digest | " + " | ".join(hids) + " |"
        sep = "|---|---|" + "|".join(["---"] * len(hids)) + "|"
        lines.append(header)
        lines.append(sep)
        for r in seeds:
            digest_short = r.run_digest[:12] if r.run_digest else "(none)"
            row = (
                f"| {r.seed} | `{digest_short}` | "
                + " | ".join(r.verdicts[hid].outcome.value for hid in hids)
                + " |"
            )
            lines.append(row)
        lines.append("")

    lines.append("## Verdict")
    lines.append("")
    if not any_unstable:
        lines.append(
            "Verdict distribution is unanimous across all seeds for every "
            "hypothesis in every dataset evaluated. The H1-H6 outcomes "
            "reported in the Shielded Q-MDP methods paper are seed-invariant "
            "under the tested RNG realisations."
        )
    else:
        lines.append(
            "At least one hypothesis shows verdict variation across seeds. "
            "Review the per-seed detail table above to identify which "
            "(dataset, hypothesis, seed) combination produced the divergence "
            "before citing this report in a reviewer response."
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_csv_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_csv_strs(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Multi-seed verdict stability check for the Shielded Q-MDP "
            "H1-H6 falsifiable hypothesis suite."
        ),
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help=(
            f"Comma-separated datasets (default: {','.join(DEFAULT_DATASETS)}; "
            "choices: busn9860, polish)"
        ),
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help=(f"Comma-separated RNG seeds (default: {','.join(str(s) for s in DEFAULT_SEEDS)})"),
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=DEFAULT_N_BOOT,
        help=f"Bootstrap replicates per run (default {DEFAULT_N_BOOT})",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for per-seed result JSONs + aggregate outputs",
    )
    args = parser.parse_args(argv)

    datasets = _parse_csv_strs(args.datasets)
    seeds = _parse_csv_ints(args.seeds)

    bad = [d for d in datasets if d not in VALID_DATASETS]
    if bad:
        raise SystemExit(f"Unknown dataset(s): {bad}. Valid choices: {sorted(VALID_DATASETS)}")
    if not seeds:
        raise SystemExit("No seeds supplied.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    per_dataset_per_seed: dict[str, list[PerSeedResult]] = {}
    per_dataset_aggregates: dict[str, dict[str, dict[str, Any]]] = {}

    for ds in datasets:
        per_seed_results: list[PerSeedResult] = []
        for seed in seeds:
            output_path = args.artifacts_dir / f"empirical_results_{ds}_seed{seed}.json"
            try:
                run_empirical_for_seed(ds, seed, args.n_boot, output_path)
            except subprocess.CalledProcessError as exc:
                print(
                    f"ERROR: run_empirical.py failed for dataset={ds} seed={seed}: {exc}",
                    file=sys.stderr,
                )
                return 2
            data = load_result(output_path)
            verdicts = evaluate_all(data)
            per_seed_results.append(
                PerSeedResult(
                    dataset=ds,
                    seed=seed,
                    run_digest=str(data.get("run_digest", "")),
                    verdicts=verdicts,
                )
            )
        aggregate = aggregate_verdicts(per_seed_results)
        per_dataset_per_seed[ds] = per_seed_results
        per_dataset_aggregates[ds] = aggregate

        agg_json_path = args.artifacts_dir / f"empirical_results_multiseed_{ds}_{timestamp}.json"
        write_aggregate_json(ds, per_seed_results, aggregate, agg_json_path)
        print(f"Wrote aggregate JSON: {agg_json_path}")

    md_path = args.artifacts_dir / f"multiseed_stability_report_{timestamp}.md"
    write_markdown_report(per_dataset_aggregates, per_dataset_per_seed, md_path)
    print(f"Wrote markdown report: {md_path}")

    all_unanimous = all(
        info["unanimous"] for agg in per_dataset_aggregates.values() for info in agg.values()
    )
    return 0 if all_unanimous else 1


if __name__ == "__main__":
    sys.exit(main())
