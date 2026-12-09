# Empirical artefacts

Per-regime champion-versus-challenger results produced by `shiremoot_finance.empirical_runner.EmpiricalRunner.run()`. These artefacts are gitignored by the repository's `artifacts/*.json` rule; the committed reference snapshots exercised by the integration test suite reside in `tests/integration/fixtures/`.

## Expected files (gitignored, local-only)

| File | Produced by |
|---|---|
| `empirical_results_synthetic.json` | Continuous integration run on the synthetic benchmark |
| `empirical_results_busn9860.json` | Local evaluation on the Taiwanese BUSN9860 dataset (Kaggle `fedesoriano/company-bankruptcy-prediction`) |
| `empirical_results_polish.json` | Local evaluation on the Polish Companies Bankruptcy dataset (UCI #365, consolidated across horizons) |

## Schema

Each artefact serialises, per regime:

| Field | Type | Description |
|---|---|---|
| `regime_id` | string | Identifier for the regime slice (e.g. `pre_stress`, `year_1`) |
| `regime_order` | integer | Ordering index within the benchmark |
| `n_train` | integer | Training-sample size |
| `n_holdout` | integer | Holdout-sample size |
| `positive_fraction_holdout` | float | Fraction of positive-class examples in the holdout |
| `champion_f1` | float | Macro-averaged F1 point estimate for the SMOTE-balanced stacked ensemble champion |
| `challenger_f1` | float | Macro-averaged F1 point estimate for the multilayer perceptron challenger |
| `ci_lower` | float | Lower endpoint of the 95 per cent percentile bootstrap confidence interval of the F1 difference |
| `ci_upper` | float | Upper endpoint of the same interval |
| `verdict` | enum | One of `CHAMPION_WINS`, `CHALLENGER_WINS`, `INCONCLUSIVE` |
| `parsimony_flag_rate` | float | Lower-bound heuristic proxy from the empirical runner (per-sample full-gate pass deferred to future work) |
| `handback_rate` | float | Fraction of decisions on which the shielded controller handed back to the SMF holder |

A top-level `provenance` object records the random seed (`42`), the number of bootstrap replicates (`1000`), the dataset SHA-256, and a SHA-256 digest computed over the canonical serialisation of the complete artefact.

## Reference provenance digests

As cited in §VII.D of the methods paper and reproducible against release `v1.0.0-slice10` (commit SHA `96336e5`):

| Benchmark | Reference SHA-256 prefix |
|---|---|
| Taiwanese BUSN9860 | `31a04334cd4c…` |
| Polish Companies Bankruptcy | `a39d60f5a9f5…` |

## Gitignore policy

The repository's root `.gitignore` carries the rule that keeps these files local to the evaluator's machine:

```
# Empirical run artefacts are local-only
artifacts/*.json
```

Rationale: these files are regenerable from the empirical runner and the reference snapshots committed under `tests/integration/fixtures/`. Keeping them out of version control avoids repository bloat and the reviewer-confusion risk of two sources of truth.

## Reproduction (programmatic)

```python
from shiremoot_finance.data_loader_polish_patch import load_dataset_by_name
from shiremoot_finance.regime_splitter import RegimeSplitter, RegimeSplitMode
from shiremoot_finance.empirical_runner import EmpiricalRunner, write_run_result
from pathlib import Path
import numpy as np

X, y, meta = load_dataset_by_name("busn9860")  # or "polish", "synthetic"
splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
runner = EmpiricalRunner(
    champion_factory=lambda: <champion constructor>,
    challenger_factory=lambda: <challenger constructor>,
    splitter=splitter,
)
result = runner.run(X, y, meta, time_index=np.arange(len(y)))
write_run_result(result, Path("artifacts/empirical_results_busn9860.json"))
```

For the end-to-end command-line protocol, see [`scripts/README.md`](../scripts/README.md).
