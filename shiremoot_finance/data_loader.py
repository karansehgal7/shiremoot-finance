"""
Shiremoot Finance — Pillar C: Data Loader (Commit 6).

Single entry point for loading the empirical dataset that drives
Slice 9 champion-vs-challenger evaluation.

Contract:
    X, y, meta = load_dataset()

    X   : np.ndarray, shape (n, d), float64 features
    y   : np.ndarray, shape (n,),   int32 {0, 1} labels
    meta: DatasetMeta — provenance, source, class balance, dimensions

Behaviour:
    - Reads local `data/busn9860.csv` when present (BUSN9860 real data).
    - Falls back to `sklearn.make_classification` synthetic benchmark
      with ~10% positive imbalance when the CSV is absent.
    - CI pipelines never commit the real data to the repo; synthetic
      fallback guarantees reproducibility of CI without BUSN9860.

ACCA/CA Compliance Baseline coverage:
    Finding 3 — Synthetic-data circularity (IFRS 9 adequacy): meta
        carries `source` ("real" | "synthetic") and `provenance`
        string, and the loader never silently substitutes synthetic
        data without declaring it.

References:
    - Roadmap: docs/shiremoot_finance_slice_8_commit_roadmap.md v2.2 §6 Slice 9 Commit 6
    - BUSN9860 Kent Business School MSc dissertation dataset
    - Chawla et al. 2002 (SMOTE)
    - IFRS 9 ECL modelling requirements
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.datasets import make_classification

DEFAULT_DATA_PATH = Path("data/busn9860.csv")
DEFAULT_SYNTHETIC_N_SAMPLES = 2000
DEFAULT_SYNTHETIC_N_FEATURES = 20
DEFAULT_SYNTHETIC_POSITIVE_FRACTION = 0.10
DEFAULT_SEED = 42


# ---------------------------------------------------------------------- #
# Enums + dataclasses                                                     #
# ---------------------------------------------------------------------- #


class DataSource(str, Enum):
    """Where the data came from."""

    REAL = "real"
    SYNTHETIC = "synthetic"


@dataclass(frozen=True)
class DatasetMeta:
    """
    Provenance metadata for a loaded dataset.

    Attributes:
        source:                  DataSource.REAL or DataSource.SYNTHETIC.
        provenance:              Human-readable description of origin.
        n_samples:               Number of rows.
        n_features:              Number of feature columns.
        positive_fraction:       Fraction of y == 1 in the loaded set.
        local_path:              Path to local CSV if read from disk.
        synthetic_seed:          Seed used when generating synthetic data.
    """

    source: DataSource
    provenance: str
    n_samples: int
    n_features: int
    positive_fraction: float
    local_path: Optional[Path] = None
    synthetic_seed: Optional[int] = None

    @property
    def is_real(self) -> bool:
        return self.source is DataSource.REAL

    @property
    def is_synthetic(self) -> bool:
        return self.source is DataSource.SYNTHETIC


# ---------------------------------------------------------------------- #
# Public API                                                              #
# ---------------------------------------------------------------------- #


def load_dataset(
    data_path: Optional[Path] = None,
    allow_synthetic_fallback: bool = True,
    synthetic_seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, DatasetMeta]:
    """
    Load the Slice 9 evaluation dataset.

    Reads local CSV if present; otherwise falls back to synthetic.

    Args:
        data_path:                 Path to BUSN9860 CSV. Defaults to
                                   ``data/busn9860.csv``.
        allow_synthetic_fallback:  If False and CSV is absent, raises.
        synthetic_seed:            Seed for synthetic generation.
    """
    path = data_path if data_path is not None else DEFAULT_DATA_PATH

    if path.exists():
        return load_busn9860(path)

    if not allow_synthetic_fallback:
        raise FileNotFoundError(
            f"Real dataset not found at {path} and synthetic fallback "
            f"was disabled."
        )

    return load_synthetic(seed=synthetic_seed)


def load_busn9860(
    path: Path = DEFAULT_DATA_PATH,
) -> tuple[np.ndarray, np.ndarray, DatasetMeta]:
    """
    Load the real BUSN9860 CSV.

    Expects a CSV with a header row where the last column is the binary
    label and all other columns are numeric features.
    """
    if not path.exists():
        raise FileNotFoundError(f"BUSN9860 CSV not found at {path}")

    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError(
            f"BUSN9860 CSV at {path} has fewer than 2 rows (need header + data)"
        )

    header, *data_rows = rows
    if len(header) < 2:
        raise ValueError(
            f"BUSN9860 CSV at {path} needs at least 2 columns "
            f"(features + label), got {len(header)}"
        )

    parsed: list[list[float]] = []
    labels: list[int] = []
    for row_idx, row in enumerate(data_rows, start=2):
        if len(row) != len(header):
            raise ValueError(
                f"Row {row_idx} has {len(row)} columns, expected {len(header)}"
            )
        try:
            feature_vals = [float(v) for v in row[:-1]]
            label_val = int(float(row[-1]))
        except ValueError as e:
            raise ValueError(
                f"Row {row_idx} has non-numeric cell: {e}"
            ) from e
        if label_val not in (0, 1):
            raise ValueError(
                f"Row {row_idx} label must be 0 or 1, got {label_val}"
            )
        parsed.append(feature_vals)
        labels.append(label_val)

    X = np.asarray(parsed, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    meta = DatasetMeta(
        source=DataSource.REAL,
        provenance=(
            f"BUSN9860 Kent Business School MSc dissertation dataset "
            f"(local file: {path})"
        ),
        n_samples=len(y),
        n_features=X.shape[1],
        positive_fraction=float(y.mean()),
        local_path=path,
    )
    return X, y, meta


def load_synthetic(
    n_samples: int = DEFAULT_SYNTHETIC_N_SAMPLES,
    n_features: int = DEFAULT_SYNTHETIC_N_FEATURES,
    positive_fraction: float = DEFAULT_SYNTHETIC_POSITIVE_FRACTION,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, DatasetMeta]:
    """
    Generate the synthetic benchmark used by CI (and when BUSN9860 is absent).

    Uses sklearn.make_classification with class_weight-equivalent imbalance
    via the ``weights`` parameter.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if n_features <= 0:
        raise ValueError(f"n_features must be positive, got {n_features}")
    if not 0.0 < positive_fraction < 1.0:
        raise ValueError(
            f"positive_fraction must be in (0, 1), got {positive_fraction}"
        )

    X_raw, y_raw = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=max(0, n_features // 4),
        n_classes=2,
        weights=[1.0 - positive_fraction, positive_fraction],
        flip_y=0.01,
        class_sep=1.0,
        random_state=seed,
    )
    X = np.asarray(X_raw, dtype=np.float64)
    y = np.asarray(y_raw, dtype=np.int32)

    meta = DatasetMeta(
        source=DataSource.SYNTHETIC,
        provenance=(
            f"sklearn.make_classification(n_samples={n_samples}, "
            f"n_features={n_features}, positive_fraction={positive_fraction}, "
            f"seed={seed}) — Shiremoot Finance synthetic benchmark"
        ),
        n_samples=len(y),
        n_features=X.shape[1],
        positive_fraction=float(y.mean()),
        synthetic_seed=seed,
    )
    return X, y, meta


__all__ = [
    "DEFAULT_DATA_PATH",
    "DataSource",
    "DatasetMeta",
    "load_dataset",
    "load_busn9860",
    "load_synthetic",
]
