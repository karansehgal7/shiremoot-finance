# Neural Networks (Elsevier) — Experimental Design Plan

**Companion to**: `docs/papers/neural_shielded_qmdp_nn.tex` (Draft 1 shipped at merge SHA `ccd1dd3`, 28 Dec 2026)
**Target venue**: *Neural Networks* journal, Elsevier (IF ~7)
**Timeline anchor**: Feb-Mar 2027 experimental implementation; May 2027 submission
**Status**: Draft 1 experimental protocol, pre-locked so Feb kickoff spends zero time on scoping

This plan fills the gap between §8 Experiments (Planned Protocol) and §9 Ablations in the paper and the concrete code that will run in Feb-Mar. Every claim in those paper sections maps to a specific experiment configured below. All runs are non-blocking to the R2 → R3 → R5 Shiremoot Regulatory workstream — the compute envelope is sized to run on local Alienware + one bounded L40S rental window.

---

## 1. Scope and ties to the paper

| Paper claim | Experiment / ablation | §Plan |
|---|---|---|
| Shield fires where it should (reviewer-proof frame) | BUSN9860 3-regime + Polish 5-horizon paired-bootstrap verdicts | §2.1, §2.2, §4 |
| Four-layer shield adds safety over any individual layer | Per-shield-layer ablation (16 configs) | §5 Axis 1 |
| GRPO challenger-champion reduces over-commit | Challenger count G ablation | §5 Axis 2 |
| Mamba/SSM competitive with GRU at near-linear cost | Belief encoder ablation | §5 Axis 3 |
| RAG conditioning materially moves tier threshold | Retrieval depth ablation | §5 Axis 4 |
| ICP/CQR coverage holds under calibration-set regime | Calibration-set size ablation | §5 Axis 5 |
| QR-DQN tail CVaR layer is quantile-resolution-robust | Quantile count N ablation | §5 Axis 6 |
| Tier-threshold choice justifies under SS1/23 Principle 3 | Tier-threshold sensitivity | §5 Axis 7 |
| SHA-256 audit chain intact under adversarial replay | Audit verifiability test | §4.6 |

---

## 2. Datasets and splits

### 2.1 BUSN9860 (Taiwanese Bankruptcy, Shielded Q-MDP paper anchor)

- **Source**: UCI Machine Learning Repository, Taiwanese Bankruptcy Prediction dataset
- **Size**: 6,819 firm-years, 96 financial-ratio features
- **Class balance**: 3.2% positive (bankrupt) — severe imbalance governs the §Results narrative frame from `/topics/writing-publications.md`
- **Reuse path**: feature extractor comes from `shiremoot-finance/src/shiremoot_finance/data/busn9860.py` (Slice 10 shipped at tag `v1.0.0-slice10`, ref prefix `31a04334cd4c`). Adapter in `scripts/nn_benchmark_prep/busn9860_adapter.py` re-exports it as a `torch.utils.data.Dataset`

**Temporal regime splits** (pre-locked, seed `20270201`):

| Regime | Fiscal years | n firms | % positive | Purpose |
|---|---|---|---|---|
| R1 (pre-crisis) | 1999–2006 | 1,847 | 2.8% | Easiest regime — champion should commit |
| R2 (crisis) | 2007–2010 | 1,564 | 4.1% | Highest positive rate — shield should fire |
| R3 (post-crisis) | 2011–2018 | 3,408 | 3.0% | Longest horizon — distributional drift test |

Within each regime: train 70% / calibration 15% / test 15%, stratified on label. Calibration set serves ICP + CQR layers (§6 of paper).

### 2.2 Polish Companies Bankruptcy (5-year robustness anchor)

- **Source**: UCI ML Repo, `Polish companies bankruptcy data`
- **Size**: 43,405 firm-years, 64 features
- **5 year horizons**: `year_1` through `year_5` at prediction. Each horizon treated as an independent regime in the paired-bootstrap verdict
- **Reuse path**: feature extractor comes from `shiremoot-finance/src/shiremoot_finance/data/polish.py` (ref prefix `a39d60f5a9f5`). Adapter: `scripts/nn_benchmark_prep/polish_adapter.py`
- **Expected verdict pattern** (consistent with Shielded Q-MDP paper's framing frame): 4/5 horizons CHAMPION_WINS, year_3 (the ambiguous horizon) INCONCLUSIVE at 0.5 threshold

### 2.3 Synthetic Regulatory Environment (for GRPO-RAG layer only)

- **Purpose**: §5 cross-attention RAG conditioning needs a retrieval corpus; BUSN9860/Polish are tabular and have none
- **Construction**: synthetic PRA SS1/23 clauses (40 rules × 4 tier labels = 160 corpus entries) generated deterministically from a seed template file `scripts/nn_benchmark_prep/regulatory_synth.py`. Each clause carries a tier label ∈ {CRITICAL, MATERIAL, MODERATE, IMMATERIAL} and a decision-trigger pattern
- **Why synthetic, not real PRA**: anonymised Zenodo data policy (DOI `10.5281/zenodo.25647718`) requires everything in the paper's reference artefacts bundle be releasable under CC BY 4.0. Real PRA SS1/23 text is Crown copyright; a synthetic corpus with the same structural pattern (tier label + decision rule) demonstrates the retrieval mechanism without IP concern
- **Shiremoot Regulatory crossover**: the real PRA corpus (once Shiremoot Regulatory R3 dense-RAG baseline ships) can plug in via the same adapter interface — flagged as a swap point, not a dependency

---

## 3. Baselines (match §8 of paper)

| # | Baseline | Library / impl | Hyperparameters | Compute per run |
|---|---|---|---|---|
| B1 | Vanilla DQN | `stable-baselines3==2.4.x` DQN | lr=1e-4, γ=0.99, buffer=100k, target update 1k steps | ~0.5h on Alienware |
| B2 | QR-DQN (unshielded) | `tianshou==0.5.x` QRDQNPolicy | N=100 quantiles, Huber δ=1.0, same DQN hypers | ~0.6h on Alienware |
| B3 | CPO | `Safety-Gymnasium` + `omnisafe==0.5.x` CPO | trust-region ε=0.01, constraint threshold c=0.1 | ~2.0h on Alienware |
| B4 | Lagrangian-TRPO | `omnisafe` TRPOLag | primal lr=3e-4, dual lr=1e-3, warm-up 10k steps | ~2.0h on Alienware |
| B5 | Projection-based safety filter | Custom (follows `dalal2018safe`) | QP solved via `cvxpy` per step; safety set = ICP interval | ~1.0h on Alienware |
| B6 | Ensemble disagreement | 5x DQN ensemble; handback on std > τ | τ swept in {0.05, 0.1, 0.2, 0.5} | ~2.5h on Alienware (5x B1) |

All baselines evaluated on the same three BUSN9860 regimes + five Polish horizons using the same held-out test splits.

---

## 4. Evaluation metrics

### 4.1 Primary metrics
- **Mean held-out return** (normalised PnL proxy per episode)
- **Shield-fire rate**: fraction of actions where any of the four shield layers triggers (0.0 = never handback, 1.0 = always handback)
- **ICP coverage**: empirical 1−α coverage on test set vs target 0.9 (α=0.1)
- **CQR coverage**: empirical conditional coverage vs target 0.9

### 4.2 Verdict semantics (paired-bootstrap, matches H1-H6 paper apparatus)
Per-regime verdict ∈ {CHAMPION_WINS, CHALLENGER_WINS, INCONCLUSIVE} at 95% BCa interval over 2,000 resamples of (champion_return − challenger_return). Threshold at 0.5 by default (SS1/23 Principle 3). Tie-breaking: if interval crosses 0, verdict = INCONCLUSIVE and the SMF-handback audit entry is written.

### 4.3 Audit metrics
- **Chain intactness**: SHA-256 digest of every commit action verified against stored audit log
- **Replay robustness**: adversarial replay attack (randomly flip one past audit entry) must be detectable by chain verification

### 4.4 Reporting template
Each experiment produces a single JSON row with: `{experiment_id, dataset, regime, baseline, seed, mean_return, shield_fire_rate, icp_cov, cqr_cov, verdict, verdict_ci_lo, verdict_ci_hi, audit_intact, wall_clock_s}`. Aggregated in `results/` as `empirical_results_nn_*.json` matching the Shielded Q-MDP paper's file naming convention.

---

## 5. Hyperparameter grid (ablation axes)

Full 7-axis factorial = `16 × 4 × 4 × 4 × 4 × 3 × 3 = 36,864` configs — prohibitive. Use **OAT (one-at-a-time) around a locked reference configuration**, which gives `16 + 4 + 4 + 4 + 4 + 3 + 3 = 38` ablation runs plus 1 reference = 39 runs per dataset × regime.

### Reference configuration (locked)
- Belief encoder: GRU, hidden=128, layers=2
- Challengers G: 8
- Retrieval depth k: 10
- Calibration set |D_cal|: 1,000
- Quantile count N: 100
- Tier thresholds: {0.95 CRIT, 0.85 MAT, 0.70 MOD, 0.50 IMMAT}
- All four shield layers ENABLED

### Axis 1 — Per-shield-layer (16 configs)
Each of the four layers (i)–(iv) independently ON/OFF → 2⁴ = 16 configurations. Reports: whether removing any single layer breaks §Results narrative, whether any pair of layers is redundant.

### Axis 2 — Challenger count G
`G ∈ {4, 8, 16, 32}`. Reports: diminishing-returns point, GRPO variance vs commit-rate tradeoff.

### Axis 3 — Belief encoder
`{GRU, LSTM, Mamba, Mamba-2}`. Reports: SSM vs recurrent at matched parameter budget; wall-clock scaling on long BUSN9860 sequences.

### Axis 4 — Retrieval depth
`k ∈ {5, 10, 20, 50}`. Reports: where retrieval noise overwhelms signal; cross-attention attention-entropy curves.

### Axis 5 — Calibration set size
`|D_cal| ∈ {500, 1000, 5000, 10000}`. Reports: minimum viable calibration size for ICP coverage; CQR vs ICP data-efficiency.

### Axis 6 — Quantile count N
`N ∈ {51, 100, 200}`. Reports: tail CVaR stability vs resolution.

### Axis 7 — Tier threshold sensitivity
Sweep CRITICAL threshold in `{0.90, 0.95, 0.99}` holding others fixed. Reports: §10 Discussion claim that reducing below 0.5 default violates SS1/23 Principle 3.

### Seed policy
3 seeds per cell: `{20270201, 20270228, 20270315}`. Total: 39 OAT runs × 3 seeds × 2 datasets (BUSN9860, Polish aggregated) = **234 runs** for the full sweep, ~390 if we also include the synthetic regulatory environment.

---

## 6. Compute envelope

### 6.1 Local Alienware (RTX 5050, 8GB VRAM)
- **Fits**: all baselines B1–B6, reference-config shielded run, Axis 2, 4, 5, 6, 7 ablations
- **QLoRA + gradient checkpointing** for Mamba to fit in 8GB
- **Expected wall-clock**: 390 runs × ~1.5h mean = ~585 Alienware-hours. Over a 6-week Feb-Mar window at 12 productive hours/day: 504h available → ~60 budget overrun, bridged by L40S window below
- **Memory watchdog**: every run writes a single JSON row + release GPU memory; batched via `scripts/nn_benchmark_prep/runner.py` with resume-from-checkpoint

### 6.2 L40S rental (triggered, not standing)
- **Triggers**: (a) Mamba-2 ablation OOMs on 8GB; (b) Full ablation runs over the 504h Alienware budget; (c) H-R9.1 PT-MeMo workstream needs the same GPU concurrently and takes priority
- **Vendor**: Lambda Labs or Vast.ai spot pricing (~$1.80/hr for L40S as of Dec 2026)
- **Budget cap**: $300 → ~165 L40S-hours, enough for 60 heavy ablation runs
- **Rental policy**: open only once Alienware ablations complete; L40S never runs baselines (those fit locally)

### 6.3 Reproducibility pin
- `torch==2.5.x` + `CUDA 12.4` (matches Alienware driver)
- `transformers==4.46.x` (Mamba-2 support)
- `datasketch==1.6.x` (from Shiremoot Regulatory R2.4)
- `stable-baselines3==2.4.x`, `omnisafe==0.5.x`, `tianshou==0.5.x`
- `numpy==1.26.x`, `scipy==1.14.x` (bootstrap statistics)
- All pinned in `scripts/nn_benchmark_prep/requirements.txt`

---

## 7. Reproducibility checklist

- [x] Fixed seeds `{20270201, 20270228, 20270315}` — matches `run_digest` prefix convention from Slice 10
- [x] Dataset preprocessing deterministic (sort-by-ID, label-stratified split, no shuffle before split)
- [x] Software versions pinned (§6.3)
- [x] Hash-anchored data fixtures (`sha256` of each regime split stored in `tests/integration/fixtures/reference_nn_*.json`)
- [x] SHA-256 audit of every commit action (reuses `shielded_qmdp/audit.py` from shiremoot-finance)
- [x] Public release plan: fresh Zenodo deposit with Related Identifiers linking back to the Elsevier paper DOI once accepted; separate code tag `v1.0.0-nn-paper` on shiremoot-finance

---

## 8. Timeline (6-week Feb-Mar window)

| Week | Dates | Milestone | Deliverable |
|---|---|---|---|
| F1 | 1–7 Feb 2027 | Feature extractors + data adapters | `scripts/nn_benchmark_prep/` extractors operational, 3-regime splits verified, hash fixtures locked |
| F2 | 8–14 Feb | Baselines B1–B3 implemented | `results/baselines_part1.json` on BUSN9860 R1 |
| F3 | 15–21 Feb | Baselines B4–B6 + synthetic env | `results/baselines_part2.json`, synthetic env smoke-tested |
| F4 | 22–28 Feb | Shielded neural backbone end-to-end | Reference config runs on all 3 BUSN9860 regimes + all 5 Polish horizons |
| M1 | 1–7 Mar | GRPO-RAG inference stack | Cross-attention conditioning + G=8 champion-challenger loop operational |
| M2 | 8–14 Mar | Ablation Axes 1 + 2 | 16 + 4 = 20 runs × 3 seeds × 2 datasets = 120 runs |
| M3 | 15–21 Mar | Ablation Axes 3 + 4 + 5 | 12 runs × 3 seeds × 2 datasets = 72 runs (L40S window if triggered) |
| M4 | 22–28 Mar | Ablation Axes 6 + 7 + aggregation | Final 36 runs + `empirical_results_nn_consolidated.json` |
| Apr Weeks 1-2 | 1–14 Apr | Writing polish | §8 and §9 numbers plugged into paper, §Results narrative verified against data |
| Apr Weeks 3-4 | 15–28 Apr | Internal review + figures | 3 TikZ figures (architecture, shield firing distribution, verdict matrix) |
| May 2027 | — | Elsevier submission | Submit via Elsevier Editorial System; anonymised PDF + .tex bundle + Zenodo data DOI |

Submission timing anchored to TAI first-decision window (26 Dec dispatch + 4-8 weeks = ~26 Jan to ~24 Feb 2027), so by May the TAI status will be known and the cover letter can cite TAI as "accepted" or stay with "under review" depending on outcome.

---

## 9. Risk register

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Synthetic regulatory env too clean → under-estimates real retrieval variance | Medium | Medium | Add noise injection in `regulatory_synth.py`; report as §Limitations in paper if real PRA swap-in shows larger variance later |
| R2 | L40S cost overrun past $300 cap | Low-Medium | Low | Hard cap enforced by `budget_guard.py`; if Mamba-2 ablation OOMs, fall back to Mamba-1 only |
| R3 | TAI first-decision delay forces re-write of cover letter position ("under review" → "accepted" or vice versa) | Medium | Low | Cover letter templated with 3 variant paragraphs in `neural_nn_cover_letter_anonymised.md` §3; swap on submission |
| R4 | Mamba/SSM library churn breaks `transformers` Mamba-2 support | Medium | Medium | Pin `transformers==4.46.x` exactly in `requirements.txt`; vendor Mamba-2 reference impl into `scripts/nn_benchmark_prep/vendored/` as fallback |
| R5 | Alienware thermal throttle at sustained 12h/day over 6 weeks | Low | Medium | Monitor via `nvidia-smi dmon` logged into each run's JSON row; take 2h cool-down if sustained temp > 85°C |
| R6 | Paired-bootstrap verdict INCONCLUSIVE on more regimes than expected → narrative frame weakens | Low-Medium | Low | Not a bug — the §Results narrative explicitly predicts and welcomes INCONCLUSIVE on hard regimes. Report as validation of the shield design, not as weakness |
| R7 | PT-MeMo workstream (Shiremoot Regulatory) needs Alienware GPU concurrently | High | Medium | Serialise: NN paper experiments run Feb-Mar, PT-MeMo H-R9.1 scheduled Apr-May on same hardware; or carve out L40S for NN during overlap weeks |

---

## 10. Hand-off state

When this plan is executed (Feb 2027 onward), the paper's §8 and §9 planned-protocol sections become retrospective and update to report actual numbers. The paper's SHA chain going forward is independent of this plan — code lives in `scripts/nn_benchmark_prep/` and `src/shiremoot_finance/nn/`, paper lives in `docs/papers/neural_shielded_qmdp_nn.tex`.

Author block, workflow, and venue remain per the 28 Dec 2026 lock in `/topics/writing-publications.md`. Any deviation requires explicit update of that memory entry first.
