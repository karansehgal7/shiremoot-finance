# scripts/

One-off scripts for Slice 10+.

## run_empirical.py — Commit 9 empirical runner

Produces the real-data numbers that populate §Results of the Shielded
Q-MDP methods paper. Not part of CI (it needs the real datasets that
are gitignored).

### Usage (from repo root)

```powershell
# Step 1 — BUSN9860 (Taiwanese) — 3-regime equal-count time-index split
python scripts/run_empirical.py `
    --dataset busn9860 `
    --output artifacts/empirical_results_busn9860.json

# Step 2 — Polish (UCI consolidated) — 5-regime by-horizon label split
python scripts/run_empirical.py `
    --dataset polish `
    --output artifacts/empirical_results_polish.json
```

### Runtime expectations

| Dataset | Rows | Regimes | Approx. runtime (laptop CPU) |
|---|---|---|---|
| BUSN9860 | 6,819 | 3 | ~5-10 minutes |
| Polish   | 43,405 | 5 | ~20-40 minutes |

Lower with `--n-boot 500` (half runtime, still valid CI).

### Wiring

- **Champion:**  `CalibratedBeliefEstimator(method="stacked+smote")` (Commit 3)
- **Challenger:** `PyTorchNeuralChallenger` (Commit 3, 3-layer MLP + Adam + BCE + early stopping)
- **Splitter:**   `RegimeSplitter` BY_TIME_INDEX (BUSN9860) / BY_SYNTHETIC_REGIME_LABELS (Polish)
- **Bootstrap:**  1000 replicates (default), 95% CI

### Output

`artifacts/empirical_results_<dataset>.json` — gitignored by the
existing `artifacts/*.json` rule. Send BOTH JSON files back to me after
local runs — I'll fold numbers into `shielded_qmdp_methods_paper.tex`
§Results for Commit 9.
