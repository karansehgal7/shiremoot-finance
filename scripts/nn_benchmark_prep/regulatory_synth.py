"""Synthetic PRA SS1/23 corpus generator for GRPO-RAG cross-attention experiments.

Produces 160 tier-labelled synthetic regulatory clauses (40 rules × 4 tiers) with
decision-trigger patterns. Used only for §5 cross-attention RAG experiments —
BUSN9860 and Polish are tabular and have no retrieval corpus.

See `docs/papers/neural_nn_plan.md` §2.3 for scope and rationale.
Implementation lands Feb 2027 Week 2 (F3 milestone).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

TIER_LABELS: Final[tuple[str, ...]] = ("CRITICAL", "MATERIAL", "MODERATE", "IMMATERIAL")
RULES_PER_TIER: Final[int] = 40
CORPUS_SIZE: Final[int] = len(TIER_LABELS) * RULES_PER_TIER  # 160

SYNTH_SEED: Final[int] = 20270201


@dataclass(frozen=True)
class SyntheticClause:
    """One synthetic regulatory clause with tier label and trigger pattern."""

    clause_id: str
    tier: str  # one of TIER_LABELS
    text: str
    decision_trigger_pattern: str  # abstract spec like "if feature_X exceeds Y then CRIT handback"
    sha256_fixture: str

    def __post_init__(self) -> None:
        if self.tier not in TIER_LABELS:
            raise ValueError(f"unknown tier: {self.tier}")


def generate_synthetic_corpus() -> tuple[SyntheticClause, ...]:
    """Generate the full 160-clause synthetic corpus deterministically.

    Seed-stable so that the same Zenodo deposit holds identical corpus content
    across the paper's reference artefact bundle.
    """
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F3 milestone")


def noise_injection(
    corpus: tuple[SyntheticClause, ...],
    noise_level: float,
) -> tuple[SyntheticClause, ...]:
    """Apply controlled noise to simulate real retrieval variance.

    Per neural_nn_plan.md §9 R1: mitigate the risk that a too-clean synthetic
    env under-estimates real PRA retrieval variance. Noise level ∈ [0, 1].
    """
    if not (0.0 <= noise_level <= 1.0):
        raise ValueError(f"noise_level must be in [0, 1]; got {noise_level}")
    raise NotImplementedError("scaffolded 28 Dec 2026; implementation lands Feb 2027 F3 milestone")
