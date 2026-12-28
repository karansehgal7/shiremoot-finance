"""Experiment orchestrator for the Neural Networks paper benchmark sweep.

Features per neural_nn_plan.md §6:
- Resume-from-checkpoint (JSON row written per run, re-entry skips completed)
- GPU memory watchdog (nvidia-smi dmon logged per run)
- Thermal throttle detection (pause 2h if sustained temp > 85°C)
- Budget guard delegation to budget_guard.py

Implementation lands Feb 2027 Week 1 (F1 milestone).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

RESULTS_DIR: Final[Path] = Path("results")
CHECKPOINT_FILE: Final[Path] = RESULTS_DIR / "runner_checkpoint.json"

MAX_SUSTAINED_TEMP_C: Final[float] = 85.0
THERMAL_COOLDOWN_SECONDS: Final[int] = 2 * 3600  # 2h per neural_nn_plan.md §9 R5


@dataclass(frozen=True)
class RunKey:
    """Uniquely identifies one experiment cell for checkpoint resumption."""

    kind: str  # "baseline" | "reference" | "ablation"
    identifier: str  # e.g. "B1_vanilla_dqn" or "shield_layers=0b1011"
    seed: int
    dataset: str
    regime_or_horizon: str

    def to_hash(self) -> str:
        """Stable string hash for use as checkpoint key."""
        return f"{self.kind}:{self.identifier}:{self.seed}:{self.dataset}:{self.regime_or_horizon}"


def load_checkpoint() -> dict[str, dict[str, object]]:
    """Load the set of already-completed runs from the checkpoint file."""
    if not CHECKPOINT_FILE.exists():
        return {}
    with CHECKPOINT_FILE.open() as fh:
        data: dict[str, dict[str, object]] = json.load(fh)
    return data


def save_result(key: RunKey, result: dict[str, object]) -> None:
    """Append a result row to the checkpoint and the consolidated results file."""
    RESULTS_DIR.mkdir(exist_ok=True)
    checkpoint = load_checkpoint()
    checkpoint[key.to_hash()] = result
    with CHECKPOINT_FILE.open("w") as fh:
        json.dump(checkpoint, fh, indent=2, sort_keys=True)


def is_completed(key: RunKey) -> bool:
    """Check whether this run has already produced a result."""
    return key.to_hash() in load_checkpoint()


def monitor_gpu_temperature() -> float | None:
    """Return the current GPU temperature in Celsius via nvidia-smi.

    Returns None if nvidia-smi is unavailable (e.g. running on CPU-only CI env).
    """
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F1")


def main() -> int:
    """Run the full sweep: baselines → reference → ablations.

    Respects checkpoint resumption and the L40S budget cap.
    """
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F1")


if __name__ == "__main__":
    raise SystemExit(main())
