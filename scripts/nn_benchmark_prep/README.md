# `nn_benchmark_prep` — Neural Networks paper benchmark scaffold

**Scope**: Feb–Mar 2027 experimental pipeline for the Neural Networks (Elsevier) submission at `docs/papers/neural_shielded_qmdp_nn.tex`.
**Design doc**: `docs/papers/neural_nn_plan.md` (the single source of truth for scope, splits, baselines, metrics, hyperparameters, timeline).
**Status**: scaffolded 28 Dec 2026; not production-ready. Implementation lands Feb 2027 per the plan's §8 timeline.

## Structure

```
scripts/nn_benchmark_prep/
├── README.md                # this file
├── __init__.py              # package marker (keeps the dir importable)
├── requirements.txt         # pinned dependencies (torch, stable-baselines3, omnisafe, etc.)
├── busn9860_adapter.py      # wraps shiremoot_finance.data.busn9860 as a torch Dataset with regime splits
├── polish_adapter.py        # wraps shiremoot_finance.data.polish with 5 year horizons
├── regulatory_synth.py      # synthetic PRA SS1/23 corpus generator for GRPO-RAG experiments
├── baselines.py             # B1-B6 baseline runners (DQN, QR-DQN, CPO, TRPO-Lag, projection, ensemble)
├── ablations.py             # 7-axis OAT ablation driver
├── runner.py                # orchestrator: resume-from-checkpoint, GPU memory watchdog, JSON output
└── budget_guard.py          # L40S rental cost cap enforcement
```

## Why in `scripts/` not `src/`

These are experiment orchestration scripts, not production code. They import from `shiremoot_finance.data` (which lives in `src/`) but their own logic is not part of the installed package. This matches the Slice 10 convention where `scripts/run_empirical.py` was similarly in `scripts/` not `src/`.

Once experimental results land (Mar 2027), any reusable neural-architecture components (CNN encoder, Mamba belief head, QR-DQN with CVaR, cross-attention block, GRPO sampler) graduate from `scripts/` into `src/shiremoot_finance/nn/` as proper package modules.

## Input dependencies (upstream)

- `shiremoot_finance.data.busn9860` — Taiwanese bankruptcy feature extractor (SHA `v1.0.0-slice10`)
- `shiremoot_finance.data.polish` — Polish Companies Bankruptcy feature extractor (SHA `v1.0.0-slice10`)
- `shiremoot_finance.shielded_qmdp.audit` — SHA-256 commit-digest helper (reused for audit metrics)

## Output artefacts (downstream)

- `results/baselines_part1.json` — baselines B1–B3 on BUSN9860 R1
- `results/baselines_part2.json` — baselines B4–B6 on BUSN9860 R1
- `results/empirical_results_nn_consolidated.json` — full ablation sweep (234 rows at full seed coverage)
- `tests/integration/fixtures/reference_nn_*.json` — hash-anchored reference splits

All JSON files use the schema documented in `docs/papers/neural_nn_plan.md` §4.4.

## Reproducibility pins

See `requirements.txt` for exact version pins. Reproduce with:

```bash
cd D:\shiremoot-finance
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .[dev,corpora,normalize]
pip install -r scripts/nn_benchmark_prep/requirements.txt
```

## Runtime invariants (CI-env preflight for experiment runs)

Per the preflight discipline locked after R2.3 and validated on R2.4:
1. Clean `[dev,corpora,normalize]` install
2. `ruff format --check` passes
3. `ruff check` passes
4. `mypy --strict` passes on all adapter + baseline + ablation modules
5. `pytest tests/unit/nn_benchmark_prep/ -x` passes

Every experiment run writes its SHA-256 audit digest to the JSON row for post-hoc verification.
