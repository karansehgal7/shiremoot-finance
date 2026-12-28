"""L40S rental budget cap enforcement for the Neural Networks paper experiments.

Per neural_nn_plan.md §6.2 and §9 R2: hard cap at $300 for L40S rental window.
Enforced before every rental-mode run; local Alienware runs are unaffected.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

BUDGET_CAP_USD: Final[float] = 300.0
BUDGET_LEDGER: Final[Path] = Path("results") / "l40s_budget_ledger.json"

# Vendor price points (Dec 2026 spot pricing per neural_nn_plan.md §6.2)
L40S_HOURLY_USD: Final[float] = 1.80


@dataclass(frozen=True)
class RentalRun:
    """One L40S rental run's cost entry."""

    run_id: str
    hours_elapsed: float
    cost_usd: float
    cumulative_cost_usd: float

    @property
    def is_over_cap(self) -> bool:
        return self.cumulative_cost_usd > BUDGET_CAP_USD


def current_spend_usd() -> float:
    """Sum of all previously recorded L40S rental costs."""
    if not BUDGET_LEDGER.exists():
        return 0.0
    with BUDGET_LEDGER.open() as fh:
        entries: list[dict[str, float]] = json.load(fh)
    return sum(float(entry["cost_usd"]) for entry in entries)


def remaining_budget_usd() -> float:
    return max(0.0, BUDGET_CAP_USD - current_spend_usd())


def can_afford(hours: float) -> bool:
    """Whether the next L40S rental window of `hours` hours fits under the cap."""
    projected_cost = hours * L40S_HOURLY_USD
    return projected_cost <= remaining_budget_usd()


def record_rental_run(run_id: str, hours_elapsed: float) -> RentalRun:
    """Record a completed L40S rental run and return its ledger entry."""
    cost = hours_elapsed * L40S_HOURLY_USD
    cumulative = current_spend_usd() + cost
    entry = RentalRun(
        run_id=run_id,
        hours_elapsed=hours_elapsed,
        cost_usd=cost,
        cumulative_cost_usd=cumulative,
    )

    BUDGET_LEDGER.parent.mkdir(exist_ok=True)
    existing: list[dict[str, float]] = []
    if BUDGET_LEDGER.exists():
        with BUDGET_LEDGER.open() as fh:
            existing = json.load(fh)
    existing.append(
        {
            "run_id": run_id,
            "hours_elapsed": hours_elapsed,
            "cost_usd": cost,
            "cumulative_cost_usd": cumulative,
        }
    )
    with BUDGET_LEDGER.open("w") as fh:
        json.dump(existing, fh, indent=2)

    return entry
