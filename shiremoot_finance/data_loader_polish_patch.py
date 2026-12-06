"""
Patch module: adds load_polish() to shiremoot_finance.data_loader for
Slice 10 dual-dataset architectural support.

The Polish Companies Bankruptcy dataset (UCI) is the robustness
secondary that the Shielded Q-MDP IJCNN/TNNLS paper will cite in
§Threats-to-validity as the cross-jurisdictional replication check.

INTENDED INTEGRATION: these functions are appended to the existing
shiremoot_finance/data_loader.py on main (which already has
load_dataset(), load_busn9860(), load_synthetic(), DatasetMeta).

Expected local file layout:
    data/polish_bankruptcy.csv  — Polish Companies Bankruptcy from UCI
                                   (https://archive.ics.uci.edu/dataset/365),
                                   consolidated to a single CSV with
                                   last column = binary {0, 1} label.

Public-facing API additions:
    - DEFAULT_POLISH_PATH: Path constant
    - load_polish(path): CSV reader with same validation shape as busn9860
    - load_dataset_by_name(name): dispatcher accepting "busn9860" | "polish"
                                   | "synthetic"
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from shiremoot_finance.data_loader import (
    DatasetMeta,
    DataSource,
    load_busn9860,
    load_synthetic,
)

DEFAULT_POLISH_PATH = Path("data/polish_bankruptcy.csv")


def load_polish(
    path: Path = DEFAULT_POLISH_PATH,
) -> tuple[np.ndarray, np.ndarray, DatasetMeta]:
    """
    Load the Polish Companies Bankruptcy dataset (UCI robustness secondary).

    Reuses the exact same CSV contract as load_busn9860:
      - header row required
      - last column binary label {0, 1}
      - all other columns numeric features

    The provenance string distinguishes this from BUSN9860 so Finding 3
    audit can tell them apart.
    """
    X, y, meta = load_busn9860(path)
    # Override the provenance string to name the Polish source
    polish_meta = DatasetMeta(
        source=DataSource.REAL,
        provenance=(
            f"Polish Companies Bankruptcy (UCI #365) — cross-jurisdictional "
            f"robustness secondary for Shiremoot Finance Slice 10 §Results "
            f"(local file: {path})"
        ),
        n_samples=meta.n_samples,
        n_features=meta.n_features,
        positive_fraction=meta.positive_fraction,
        local_path=path,
    )
    return X, y, polish_meta


def load_dataset_by_name(
    name: str,
    *,
    synthetic_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, DatasetMeta]:
    """
    Named-dispatch loader for the empirical_runner CLI.

    Args:
        name: one of "busn9860" | "polish" | "synthetic"
    """
    normalised = name.strip().lower()
    if normalised == "busn9860":
        return load_busn9860()
    if normalised == "polish":
        return load_polish()
    if normalised == "synthetic":
        return load_synthetic(seed=synthetic_seed)
    raise ValueError(
        f"Unknown dataset name {name!r}; expected one of "
        f"'busn9860', 'polish', 'synthetic'"
    )


__all__ = [
    "DEFAULT_POLISH_PATH",
    "load_polish",
    "load_dataset_by_name",
]
