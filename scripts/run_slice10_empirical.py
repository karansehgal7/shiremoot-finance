"""
Slice 10 Commit 9 empirical runner — produces the real numbers that
populate §Results of the Shielded Q-MDP methods paper.

Usage (from repo root):

    # BUSN9860 (Taiwanese Kaggle) — 3-regime equal-count time-index split
    python scripts/run_slice10_empirical.py \
        --dataset busn9860 \
        --output artifacts/slice10_results_busn9860.json

    # Polish (UCI consolidated) — 5-regime by-horizon label split
    python scripts/run_slice10_empirical.py \
        --dataset polish \
        --output artifacts/slice10_results_polish.json

The runner expects:
    - `data/busn9860.csv` (6,819 x 96, binary 'Bankrupt?' last column)
    - `data/polish_bankruptcy.csv` (43,405 x 66, 64 features + horizon + class)
    - `shiremoot_finance/` package importable (install with `pip install -e .`
      or run from repo root)

Wiring:
    Champion   = CalibratedBeliefEstimator(method="stacked+smote")  # Commit 3
    Challenger = PyTorchNeuralChallenger (3-layer MLP, Adam+BCE)    # Commit 3
    Splitter   = RegimeSplitter (Commit 8)
    Comparator = BootstrapComparator (Commit 5)
    Runner     = EmpiricalRunner (Commit 8)

Runtime expectations on a mid-spec laptop CPU:
    - BUSN9860 (3 regimes x ~2.2k samples): ~5-10 minutes total
    - Polish   (5 regimes x ~8.7k samples): ~20-40 minutes total

Lower the bootstrap count with --n-boot for faster runs:
    --n-boot 500   (half runtime, still valid 95% CI)
    --n-boot 200   (fastest, CI widens a little)
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np

from shiremoot_finance.belief_estimator import (
    CalibratedBeliefEstimator,
    OverfittingWarning,
    PyTorchNeuralChallenger,
)
from shiremoot_finance.data_loader import (
    DatasetMeta,
    DataSource,
    load_busn9860,
)
from shiremoot_finance.empirical_runner import EmpiricalRunner, write_run_result
from shiremoot_finance.nn_challenger import BootstrapComparator, MetricName
from shiremoot_finance.regime_splitter import RegimeSplitMode, RegimeSplitter

# ---------------------------------------------------------------------- #
# Model wrappers — thin shims so EmpiricalRunner's                       #
# SupportsFitPredictProba protocol matches both champion + challenger    #
# ---------------------------------------------------------------------- #


class ChampionWrapper:
    """CalibratedBeliefEstimator with relaxed overfit guard for sub-regime fits."""

    def __init__(self, seed: int = 20261228) -> None:
        self._inner = CalibratedBeliefEstimator(
            method="stacked+smote",
            smote=True,
            smote_k_neighbors=5,
            calibration_method="isotonic",
            seed=seed,
            overfit_threshold=0.30,
            bootstrap_samples=50,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> ChampionWrapper:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OverfittingWarning)
            warnings.simplefilter("ignore", UserWarning)
            self._inner.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # CalibratedBeliefEstimator exposes .belief(obs) per sample, but
        # the internal calibrated CalibratedClassifierCV has a vectorised
        # .predict_proba that yields the same P(y=1). Use the internal
        # handle directly for throughput; falls back to belief() if the
        # internal layout ever changes.
        inner_model = getattr(self._inner, "_model", None)
        if inner_model is not None and hasattr(inner_model, "predict_proba"):
            return inner_model.predict_proba(np.asarray(X, dtype=np.float64))
        beliefs = [self._inner.belief(x) for x in X]
        return np.array(
            [[b.distribution[0], float(1.0 - b.distribution[0])] for b in beliefs],
            dtype=np.float64,
        )


class ChallengerWrapper:
    """PyTorchNeuralChallenger with explicit float32 coercion."""

    def __init__(self, seed: int = 20261228) -> None:
        self._inner = PyTorchNeuralChallenger(
            hidden_sizes=(64, 32),
            dropout=0.2,
            lr=1e-3,
            epochs=30,
            batch_size=64,
            patience=5,
            seed=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> ChallengerWrapper:
        X_f = np.asarray(X, dtype=np.float32)
        y_f = np.asarray(y, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self._inner.fit(X_f, y_f)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = self._inner.predict_proba(np.asarray(X, dtype=np.float32))
        return np.asarray(probs, dtype=np.float64)


# ---------------------------------------------------------------------- #
# Polish loader — strips the horizon column off and returns it as         #
# regime labels (0=1year, 1=2year, ..., 4=5year)                          #
# ---------------------------------------------------------------------- #


_POLISH_HORIZON_MAP = {
    "1year": 0,
    "2year": 1,
    "3year": 2,
    "4year": 3,
    "5year": 4,
}


def load_polish_with_horizons(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, DatasetMeta]:
    """
    Load Polish consolidated CSV.

    Returns:
        X:            (n, 64) numeric features
        y:            (n,) binary class labels in {0, 1}
        horizon_lbls: (n,) regime labels in {0, 1, 2, 3, 4}
        meta:         DatasetMeta
    """
    if not path.exists():
        raise FileNotFoundError(f"Polish CSV not found at {path}")

    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError("Polish CSV has no data rows")

    header, *data_rows = rows
    horizon_idx = header.index("horizon")
    class_idx = len(header) - 1
    if horizon_idx != class_idx - 1:
        raise ValueError(
            f"Expected horizon as second-to-last column; "
            f"got horizon at {horizon_idx}, class at {class_idx}"
        )

    n = len(data_rows)
    n_features = horizon_idx  # columns before horizon
    X = np.empty((n, n_features), dtype=np.float64)
    y = np.empty(n, dtype=np.int32)
    horizon_lbls = np.empty(n, dtype=np.int32)

    for i, row in enumerate(data_rows):
        X[i] = [float(cell) for cell in row[:horizon_idx]]
        horizon_token = row[horizon_idx].strip()
        if horizon_token not in _POLISH_HORIZON_MAP:
            raise ValueError(f"Row {i + 2}: unknown horizon value {horizon_token!r}")
        horizon_lbls[i] = _POLISH_HORIZON_MAP[horizon_token]
        y[i] = int(float(row[class_idx]))

    meta = DatasetMeta(
        source=DataSource.REAL,
        provenance=(
            f"Polish Companies Bankruptcy (UCI #365) — 5-horizon consolidated (local file: {path})"
        ),
        n_samples=n,
        n_features=n_features,
        positive_fraction=float(y.mean()),
        local_path=path,
    )
    return X, y, horizon_lbls, meta


# ---------------------------------------------------------------------- #
# Main                                                                   #
# ---------------------------------------------------------------------- #


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["busn9860", "polish"],
        help="Which dataset to run",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output JSON path (artifacts/slice10_results_<name>.json)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261228,
        help="RNG seed (default: deterministic date-stamp 20261228)",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Bootstrap replicates for CI (default 1000; lower for speed)",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.6,
        help="Within-regime train/holdout split (default 0.6)",
    )
    args = parser.parse_args()

    # Determine dataset path, loader, and splitter
    if args.dataset == "busn9860":
        X, y, meta = load_busn9860(Path("data/busn9860.csv"))
        splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
        time_index: np.ndarray | None = np.arange(len(y))
        regime_labels: np.ndarray | None = None
    else:
        X, y, horizon_lbls, meta = load_polish_with_horizons(Path("data/polish_bankruptcy.csv"))
        splitter = RegimeSplitter(
            RegimeSplitMode.BY_SYNTHETIC_REGIME_LABELS,
            regime_names=("year_1", "year_2", "year_3", "year_4", "year_5"),
        )
        time_index = None
        regime_labels = horizon_lbls

    print("=" * 64)
    print(f"Dataset:   {args.dataset}")
    print(f"Rows:      {meta.n_samples}")
    print(f"Features:  {meta.n_features}")
    print(f"Positive:  {meta.positive_fraction:.4f}")
    print(f"Regimes:   {splitter.regime_names}")
    print(f"n_boot:    {args.n_boot}")
    print(f"Seed:      {args.seed}")
    print("=" * 64)
    print()
    print("Starting empirical run — this will take several minutes per regime.")
    print("Each regime: SMOTE+stacked ensemble fit, NN challenger fit,")
    print("holdout scoring, and 1000-rep bootstrap CI.")
    print()

    runner = EmpiricalRunner(
        champion_factory=lambda: ChampionWrapper(seed=args.seed),
        challenger_factory=lambda: ChallengerWrapper(seed=args.seed),
        splitter=splitter,
        comparator=BootstrapComparator(n_boot=args.n_boot, seed=args.seed),
        train_fraction=args.train_fraction,
        metric=MetricName.F1,
        seed=args.seed,
    )

    result = runner.run(
        X,
        y,
        meta,
        time_index=time_index,
        regime_labels=regime_labels,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_run_result(result, args.output)

    print()
    print("=" * 64)
    print(f"Wrote {args.output}")
    print("=" * 64)
    print()
    print("Per-regime summary:")
    for v in result.regime_verdicts:
        print(
            f"  {v['regime_name']:<12s}  "
            f"champion F1={v['champion_point']:.4f}  "
            f"challenger F1={v['challenger_point']:.4f}  "
            f"CI=[{v['ci_lower']:+.4f}, {v['ci_upper']:+.4f}]  "
            f"outcome={v['outcome']}  "
            f"parsimony={v['parsimony_flag_rate']:.3f}  "
            f"handback={v['handback_rate']:.3f}"
        )
    print()
    print("Send this JSON file back to me — I'll fold the numbers into the")
    print("Methods paper §Results for Commit 9.")


if __name__ == "__main__":
    main()
