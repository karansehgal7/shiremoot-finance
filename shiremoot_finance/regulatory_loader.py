"""
Shiremoot Finance — Pillar A: Regulatory Data Loader.

Loads SS1/23-shaped model inventory data with pydantic v2 validation and
deterministic synthetic fixture generation for CI/test purposes.

ACCA/CA Compliance Baseline coverage:
    Finding 1 — Audit Trail: each load logs source-file SHA + timestamp +
        rows loaded + rows rejected.
"""
from __future__ import annotations

import hashlib
from datetime import date, datetime, timezone
from enum import IntEnum
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator


class RiskTier(IntEnum):
    """Mirror of conformal_gating.RiskTier — tier 1 (critical) to 4 (immaterial)."""

    CRITICAL = 1
    MATERIAL = 2
    MODERATE = 3
    IMMATERIAL = 4


class ValidationStatus(IntEnum):
    """
    Where this model sits in the SS1/23 validation lifecycle.

    0 = NOT_VALIDATED (blocked from production use)
    1 = INITIAL_VALIDATION_PASSED
    2 = IN_PRODUCTION (actively deployed)
    3 = REMEDIATION_REQUIRED (open validation finding)
    4 = DECOMMISSIONED
    """

    NOT_VALIDATED = 0
    INITIAL_VALIDATION_PASSED = 1
    IN_PRODUCTION = 2
    REMEDIATION_REQUIRED = 3
    DECOMMISSIONED = 4


class ModelInventoryRecord(BaseModel):
    """
    One row of an SS1/23-shaped model inventory.

    Each record is the audit unit: anything the PRA validator would look up on
    a specific model goes here. The pydantic v2 schema enforces this strictly
    — records missing any required field are rejected at load time.
    """

    model_config = {"frozen": True, "extra": "forbid"}

    model_id: str = Field(min_length=1)
    business_unit: str = Field(min_length=1)
    risk_tier: RiskTier
    validation_status: ValidationStatus
    last_revalidation_date: Optional[date] = None
    materiality_flag: bool
    uncertainty_metadata: dict[str, float] = Field(default_factory=dict)
    source_file_sha: str = Field(default="")

    @field_validator("last_revalidation_date")
    @classmethod
    def date_not_in_future(cls, v: Optional[date]) -> Optional[date]:
        if v is not None and v > date.today():
            raise ValueError("last_revalidation_date cannot be in the future")
        return v


class LoadAuditEntry(BaseModel):
    """
    Immutable audit log entry per load operation. Finding 1 requires this.
    """

    model_config = {"frozen": True, "extra": "forbid"}

    source_path: str
    source_file_sha: str
    loaded_at: datetime
    rows_loaded: int
    rows_rejected: int
    rejected_reasons: tuple[str, ...]


class ModelInventoryLoader:
    """
    Loads a CSV or Parquet model inventory into a list of pydantic records.

    On load, writes a `LoadAuditEntry` to `self.audit_entries` capturing the
    source-file SHA, load timestamp, and reject reasons.
    """

    def __init__(self) -> None:
        self.records: list[ModelInventoryRecord] = []
        self.audit_entries: list[LoadAuditEntry] = []

    @classmethod
    def from_csv(cls, path: str | Path) -> "ModelInventoryLoader":
        loader = cls()
        loader._ingest_csv(Path(path))
        return loader

    @classmethod
    def from_parquet(cls, path: str | Path) -> "ModelInventoryLoader":
        loader = cls()
        loader._ingest_parquet(Path(path))
        return loader

    def _ingest_csv(self, path: Path) -> None:
        sha = self._file_sha(path)
        df = pd.read_csv(path)
        self._ingest_dataframe(df, source_path=str(path), source_sha=sha)

    def _ingest_parquet(self, path: Path) -> None:
        sha = self._file_sha(path)
        df = pd.read_parquet(path)
        self._ingest_dataframe(df, source_path=str(path), source_sha=sha)

    def _ingest_dataframe(
        self,
        df: pd.DataFrame,
        source_path: str,
        source_sha: str,
    ) -> None:
        loaded: list[ModelInventoryRecord] = []
        rejected_reasons: list[str] = []
        for i, row in df.iterrows():
            try:
                record = ModelInventoryRecord(
                    source_file_sha=source_sha,
                    **row.to_dict(),
                )
                loaded.append(record)
            except Exception as exc:
                rejected_reasons.append(f"row {i}: {exc}")

        self.records.extend(loaded)
        self.audit_entries.append(
            LoadAuditEntry(
                source_path=source_path,
                source_file_sha=source_sha,
                loaded_at=datetime.now(timezone.utc),
                rows_loaded=len(loaded),
                rows_rejected=len(rejected_reasons),
                rejected_reasons=tuple(rejected_reasons),
            )
        )

    @staticmethod
    def _file_sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()


class SyntheticModelInventoryFixture:
    """
    Deterministic synthetic SS1/23 model inventory for tests and CI.

    Generates N models across 5 business units + 4 risk tiers with realistic
    validation-status distributions. Deterministic under `seed`.
    """

    BUSINESS_UNITS = (
        "credit_scoring",
        "market_risk_var",
        "operational_risk_lda",
        "climate_stress",
        "fraud_detection",
    )

    def __init__(self, n_models: int = 500, seed: int = 42) -> None:
        if n_models < 20:
            raise ValueError("n_models must be >= 20 for a usable fixture")
        self._n = n_models
        self._rng = np.random.default_rng(seed)
        self._seed = seed

    def generate(self) -> list[ModelInventoryRecord]:
        records: list[ModelInventoryRecord] = []
        for i in range(self._n):
            bu = self._rng.choice(self.BUSINESS_UNITS)
            tier = RiskTier(int(self._rng.choice([1, 2, 3, 4], p=[0.1, 0.25, 0.4, 0.25])))
            status = ValidationStatus(int(self._rng.choice([0, 1, 2, 3, 4], p=[0.05, 0.15, 0.6, 0.15, 0.05])))
            revalidation = date(2024 + int(self._rng.integers(0, 3)),
                                int(self._rng.integers(1, 13)),
                                int(self._rng.integers(1, 28)))
            materiality = tier in (RiskTier.CRITICAL, RiskTier.MATERIAL)
            uncertainty = {
                "psi": float(self._rng.beta(2, 20)),
                "kl_divergence": float(self._rng.beta(2, 30)),
                "sigma_shap": float(self._rng.beta(2, 15)),
            }
            records.append(
                ModelInventoryRecord(
                    model_id=f"MDL_{i:05d}",
                    business_unit=bu,
                    risk_tier=tier,
                    validation_status=status,
                    last_revalidation_date=revalidation,
                    materiality_flag=materiality,
                    uncertainty_metadata=uncertainty,
                    source_file_sha=f"synthetic_seed_{self._seed}",
                )
            )
        return records


__all__ = [
    "RiskTier",
    "ValidationStatus",
    "ModelInventoryRecord",
    "LoadAuditEntry",
    "ModelInventoryLoader",
    "SyntheticModelInventoryFixture",
]
