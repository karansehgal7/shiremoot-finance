# Reproducibility scripts

This directory contains the reproducibility scripts for the empirical evaluation reported in *A Shielded Q-MDP Controller with Verifiable Audit Invariants for Partially Observable Decision Systems under PRA SS1/23* (Sehgal, 2026).

Both scripts are self-contained and operate on the public bankruptcy benchmarks described in §VII of the methods paper. Neither is part of the continuous integration suite, which exercises only the synthetic benchmark; the real-data runs below produce artefacts that are deliberately gitignored and must be reproduced locally for evaluator verification.

---

## `run_empirical.py` — Empirical runner

Produces the real-data empirical results that populate Tables II, III, and IV of the methods paper.

### Usage (from repository root)

```powershell
# Taiwanese BUSN9860 — three-regime equal-count temporal split
python scripts/run_empirical.py `
    --dataset busn9860 `
    --output artifacts/empirical_results_busn9860.json

# Polish Companies Bankruptcy (UCI #365, consolidated) — five-regime by-horizon split
python scripts/run_empirical.py `
    --dataset polish `
    --output artifacts/empirical_results_polish.json
```

### Runtime expectations

| Benchmark | Rows | Regimes | Approximate runtime (laptop CPU) |
|---|---|---|---|
| Taiwanese BUSN9860 | 6,819 | 3 | 5 – 10 minutes |
| Polish Companies Bankruptcy | 43,405 | 5 | 20 – 40 minutes |

Reduce runtime with `--n-boot 500` (half runtime; the 95 per cent percentile bootstrap confidence interval remains valid).

### Experimental configuration

| Component | Specification |
|---|---|
| Champion | `CalibratedBeliefEstimator(method="stacked+smote")` — Bagging + AdaBoost + Gradient Boosting stacked via logistic regression meta-learner with SMOTE rebalancing applied to the training split only |
| Challenger | `PyTorchNeuralChallenger` — three-layer multilayer perceptron with Adam optimiser, binary cross-entropy loss, and early stopping on holdout loss |
| Regime splitter | `RegimeSplitter(BY_TIME_INDEX)` for BUSN9860; `RegimeSplitter(BY_SYNTHETIC_REGIME_LABELS)` for Polish |
| Bootstrap | 1,000 percentile replicates (default); 95 per cent confidence interval |
| Verdict comparator | CHAMPION_WINS when upper confidence bound of F1 difference is below zero; CHALLENGER_WINS when lower bound is above zero; INCONCLUSIVE otherwise |
| Random seed | Fixed at 42 |

### Output schema

`artifacts/empirical_results_<dataset>.json` — gitignored by the repository's `artifacts/*.json` rule. Each artefact persists, per regime: the regime identifier and ordering, training-sample and holdout sizes, holdout positive fraction, champion and challenger F1 point estimates, the 95 per cent percentile bootstrap confidence interval of the F1 difference, the verdict, the parsimony flag firing rate, the handback rate, and a SHA-256 provenance digest computed over the canonical serialisation.

Reference run provenance digests, as cited in §VII.D of the methods paper, are `31a04334cd4c…` for BUSN9860 and `a39d60f5a9f5…` for Polish.

---

## `demo_shielded_qmdp.py` — End-to-end demonstration

Reproduces the central behavioural claim of the methods paper — *"the shield fires where it should"* — by loading either the reference empirical artefacts (where present) or the committed reference fixtures, applying the six falsifiable hypothesis evaluators (H1, H1′, H3–H6) defined in `shiremoot_finance.hypotheses`, and reporting pass or fail against the reference verdicts.

### Usage

```powershell
# Full reference comparison on both benchmarks
python scripts/demo_shielded_qmdp.py --dataset both

# Reference fixtures only (no local artefact dependency)
python scripts/demo_shielded_qmdp.py --dataset both --reference-only

# Single benchmark
python scripts/demo_shielded_qmdp.py --dataset busn9860
python scripts/demo_shielded_qmdp.py --dataset polish
```

### Exit codes

| Code | Meaning |
|---|---|
| `0` | All hypothesis evaluations match the reference verdicts |
| `1` | Regression detected against the reference verdicts |
| `2` | Missing fixture or artefact |

Exit code `0` is the acceptance criterion for reviewer-side reproduction verification.

---

## Reference commit anchor

The empirical tables reported in the methods paper correspond to repository state at commit SHA `96336e5` (release `v1.0.0-slice10`). Reproduction runs should be executed against this commit to recover the paper's verdict distribution exactly.
