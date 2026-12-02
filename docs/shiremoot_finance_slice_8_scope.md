# Shiremoot Finance — Slice 8 Scope Doc (Lane 2 Cyber-AI Finance, MVP)

**Version:** v1 (initial lock)
**Date:** 1 December 2026
**Author:** Karan Sehgal (KS)
**Scope lock methodology:** Actor-critic rigor + GRPO-level inferencing, applied across 26 systematic naming batches + 7-pillar blueprint stress-test
**Repo target:** `karansehgal7/shiremoot-finance` (private, Proprietary)
**License:** Proprietary — patent-protection path intact
**Technical dependency model:** R1 — git submodule of `pinkmate-agentic-gtm` core

---

## §1 — Executive Summary

### Product name

**Shiremoot Finance** — the governance-orchestrated AI platform for auditable Bank of England + PRA model risk management in regulated financial services.

### Position in the Shiremoot product family

**Shiremoot Finance** is the **Lane 2 Slice 8 MVP** of KS's planned three-company spin-out strategy:

| Lane | Product family | Status |
|---|---|---|
| Lane 1 | PinkMate (agentic GTM reference deployment of Q-MDP) | Shipped through Slice 7.5 + Commit B v2 sharpening; active research artefact for IEEE Cyber-AI 2026 paper + RAEng evidence pack |
| **Lane 2** | **Shiremoot product family** — **Shiremoot Finance (THIS DOC)**, Shiremoot Regulatory (Slice 8.5), Shiremoot Fairness (Slice 9), Shiremoot Stress (Slice 9.5), Shiremoot Cyber (Slice 10), Shiremoot Treasury (Slice 11), Shiremoot Advisory (Slice 12) | **Planning complete — Slice 8 ready to ship** |
| Lane 3 | **Shiremoot Climate family** — Shiremoot Climate Core + Shiremoot Climate Scope3 + further sub-products TBD; separate Companies House entity ("Shiremoot Climate Ltd") under shared Shiremoot parent brand; separate repo (`karansehgal7/shiremoot-climate`); independent Lane 3 slice numbering | Deferred — planning session starts after Lane 2 Slice 8 + 8.5 ship (~March 2027) |

### Core thesis (verbatim from the BoE blueprint locked 1 Dec 2026)

> **"How can an uncertainty-aware, verifiable AI governance framework — combining belief-state decision control (QMDP), calibrated neural risk estimation, deduplicated regulatory RAG, and synthetic adversarial stress-testing — enforce Bank of England / PRA model risk compliance (SS1/23) and systemic stability without sacrificing operational efficiency?"**

Shiremoot Finance is the reference deployment that answers this thesis in production-grade code.

### Target audience

- **Primary:** UK PRA-regulated banks + insurers + asset managers — specifically the Chief Risk Officer + Model Risk Management (MRM) + Compliance functions responsible for SS1/23 compliance
- **Secondary:** Shiremoot Advisory consulting clients — Bank of England itself, PRA supervisory statement authors, FCA AI principles team, HM Treasury financial stability team
- **Tertiary:** EU/US regulated FinServ institutions preparing for EU AI Act Article 10 + FCA Consumer Duty DP24/1 alignment who look to UK leadership as the reference standard

### Differentiation moat

**No competitor in the AI governance + FinServ MRM landscape combines ALL four pillars under one roof:**

| Competitor | QMDP shielded policy | Regulatory RAG + GRPO | Neural + GAN stress | ACCA/CA audit baseline |
|---|---|---|---|---|
| ValidMind | ❌ | Partial | ❌ | Partial |
| ModelOp | ❌ | ❌ | ❌ | Partial |
| Monitaur | ❌ | ❌ | ❌ | Partial |
| Fiddler AI | ❌ | ❌ | ❌ | ❌ |
| Arthur | ❌ | ❌ | ❌ | ❌ |
| DataRobot AI Governance | ❌ | Partial | ❌ | Partial |
| Credo AI | ❌ | ❌ | ❌ | Partial |
| **Shiremoot Finance** | **✅ Pillar A (Slice 8 MVP)** | **✅ Pillar B (Slice 8.5)** | **✅ Pillar C (Slice 9 + 9.5)** | **✅ Baseline across all pillars** |

Shiremoot Finance is the only platform that combines POMDP-grounded shielded policy + deduplicated regulatory RAG + ACCA audit baseline in one coherent product family. Each pillar is a defensible publication-grade research contribution in its own right; combined, they form a unique moat.

### Semantic positioning (institutional lineage)

**Shiremoot** = Old English *scīr-gemōt* = the pre-Norman English county assembly where Crown law was heard, taxes levied, and justice administered at the regional level. The institutional ancestor of modern English magistrates, Crown Courts, and the Bank of England's regional governance tradition traced through Great Council → Parliament → Prudential Regulation Authority.

Pitch deck one-liner:
> *"Shiremoot is the Old English word for the pre-Norman county assembly where English law, tax, and Crown justice were administered. We built Shiremoot Finance to bring that same institutional governance standard to AI decisions in UK regulated finance — verifiable, auditable, and aligned to BoE/PRA supervisory lineage from day one."*

---

## §2 — 4-Pillar Technical Framework

The Shiremoot Finance architecture rests on four technical pillars derived directly from the BoE blueprint (SS1/23 + SS2/21 + FS2/24 + CP16/22 alignment). This Slice 8 MVP implements Pillar A end-to-end; Pillars B/C/D are explicitly deferred to named sub-slices to protect MVP ship velocity.

### Pillar A — QMDP Control with Shannon-entropy handback (IN SCOPE for Slice 8 MVP)

**What it does:** Implements the uncertainty-aware shielded QMDP policy that governs autonomous AI decisions in regulated FinServ. When the model's belief state over hidden regimes exceeds entropy threshold `τ_entropy` OR the calibrated conditional tail-risk probability `P(Breach_{t+1} | b_t, a_t)` exceeds threshold `τ_risk`, the policy hands control back to a Senior Management Function (SMF) holder or a deterministic safe fallback rule.

**Why it matters:** This directly solves the BoE AI Consortium's core blocker identified in the Financial Stability Report (Nov 2026) — proving mathematically when an autonomous financial agent stops acting and escalates to a human SMF holder before a breach occurs.

**Mathematical form:**

```
Online, compute:
  Q_{QMDP}(b_t, a) = Σ_{s ∈ S} b_t(s) · Q*(s, a)
  a* = argmax_a Q_{QMDP}(b_t, a)

Compute belief Shannon entropy:
  H(b_t) = -Σ_s b_t(s) · log(b_t(s))

Compute conditional tail risk:
  P(Breach_{t+1} | b_t, a*) = Σ_s b_t(s) · P(Breach_{t+1} | S_t=s, a*)

Supervisory override rule (Constrained POMDP / Shielded Policy):
  IF H(b_t) > τ_entropy  OR  P(Breach_{t+1} | b_t, a*) > τ_risk:
      override a* → route to deterministic fallback OR SMF escalation
  ELSE:
      commit a*
```

**Technical dependencies (shared via `pinkmate/` submodule):**
- `pinkmate.qmdp_formal.SuperposedBelief` — POMDP-grounded belief state
- `pinkmate.qmdp_formal.q_mdp_commit` — base Q-MDP commit rule (from Slice 7 PinkMate)
- `pinkmate.ml.conformal.ConformalScoringWrapper` — calibrated interval scoring (from Slice 7.5 PinkMate)
- `pinkmate.ml.attribution` — σ_SHAP governance stability signal (from Slice 2 PinkMate)

### Pillar B — Regulatory RAG + Verifiable Reasoning (deferred → Shiremoot Regulatory, Slice 8.5)

**What it will do:** Deduplicated hybrid RAG over BoE/PRA/FCA/EBA regulatory corpora (SS1/23, SS2/21, FS2/24, CP16/22, DP5/22, FS2/23, FSR Nov 2026, AI in UKFS 2026, AI Consortium workshop minutes) with GRPO verifiable reasoning rewards.

**Why deferred:** Pillar B scope is 2-3 weeks of implementation; separating it ensures Slice 8 ships inside the camera-ready review window.

**Deferral target:** Shiremoot Regulatory sub-product (Slice 8.5). MeMo (arXiv 2605.15156) integration decision lands here. MIT/Berkeley/HuggingFace MeMo landscape scan is scoped as a pre-Slice-8.5 micro-slice producing `docs/memo_landscape_scan.md`.

### Pillar C.1 — Neural + Classical Challenger-Champion (deferred → Shiremoot Fairness, Slice 9)

**What it will do:** Backprop-trained temporal neural networks (Temporal Fusion Transformers, calibrated GBDT/MLP ensembles) + interpretable monotonic GBDT/GLM baselines, side-by-side out-of-time validation with PRA Principle 4 parsimony-weighted explainability scoring. Includes AIF360 (IBM) FinServ-grade fairness audits — justified HERE because credit/insurance are legally-protected attribute contexts (race/gender) where AIF360's EEOC-flavoured metrics differentiate meaningfully.

**Why deferred:** AIF360 adds ~1.5-2 GB TensorFlow transitive dependencies; separating into Slice 9 keeps Slice 8 MVP image size clean.

### Pillar C.2 — Synthetic Crisis Generalisation (deferred → Shiremoot Stress, Slice 9.5)

**What it will do:** Conditional Wasserstein GANs (WGAN-GP) conditioned on historical UK tail regimes (2008 GFC, 2020 dash-for-cash, 2022 LDI gilt yield shock) to generate arbitrage-consistent synthetic stress paths for QMDP policy robustness validation. Strict guard against synthetic-data circularity per IFRS 9 Expected Credit Loss unbiasedness requirements: GAN trajectories are used ONLY for out-of-sample adversarial red-teaming, NEVER for statutory capital/credit model training.

**Why deferred:** WGAN-GP training infrastructure is heavier-weight than Pillar A permits for a clean MVP ship.

### Pillar D — FSCS + ACCA/CA Treasury Governance (deferred → Shiremoot Treasury, Slice 11)

**What it will do:** FRN-mapped constrained liquidity allocation optimiser (mixed-integer programming over UK PRA-authorised banking licences + Temporary High Balance 6-month windows + ISA 315/540 audit-reproducibility logging) targeting zero principal-plus-accrued-interest FSCS breaches above £120,000 cap while maximising risk-adjusted yield.

**Why deferred:** FSCS treasury optimisation deserves its own sub-product due to specialist FinServ compliance machinery (FRN mapping APIs, Flagstone/Insignis integration, maker-checker payment controls).

### Cyber-resilience + CP16/22 extension (deferred → Shiremoot Cyber, Slice 10)

**What it will do:** CP16/22 operational resilience + critical third-party dimension. Open-weight local-model distillation (via GRPO reward shaping from Pillar B) running on sovereign/on-premise infrastructure to defeat the systemic concentration risk flagged in the BoE Financial Stability Report (Nov 2026) around three major cloud/foundation-model providers.

### Consulting services layer (deferred → Shiremoot Advisory, Slice 12)

**What it will do:** BoE/PRA/FCA regulatory-advisory engagement framework wrapping the full Shiremoot product family. Methodology decks + engagement playbooks + reference-implementation demos drawn from Shiremoot Finance/Regulatory/Fairness/Stress/Cyber/Treasury. Not primarily code — services layer.

---

## §3 — ACCA/CA Compliance Baseline (the six findings)

The BoE blueprint identifies six critical ACCA/CA audit findings that distinguish academic novelty from production-grade financial governance. These six findings form the **Shiremoot Compliance Baseline** — a shared compliance checklist that **every Shiremoot sub-product MUST pass structurally**, not just Slice 8.

Each Pillar A module in Slice 8 is tested against this baseline via compliance-gate tests (see §7 Test Plan).

### Finding 1 — Audit Trail & Reproducibility (ISA 315 / ISA 540 + PRA SS1/23 Principle 3)

**Critique:** Probabilistic neural networks, stochastic GRPO sampling, and dynamic RAG indexes fail financial auditability if an external auditor cannot reproduce why a credit or liquidity decision occurred on a specific date.

**Shiremoot Remediation:** Enforce immutable inference snapshots at every material decision point. Each `qmdp_shielded.commit()` call logs:
- Exact embedding model hash
- Vector index version (when Pillar B lands)
- Retrieved chunk IDs (when Pillar B lands)
- Belief vector `b_t`
- Random seed
- Model weights SHA
- Timestamp (ISO 8601 with timezone)
- Caller context (SMF holder identity, business unit)

### Finding 2 — Conceptual Soundness vs Over-Parameterisation (SS1/23 Principle 4)

**Critique:** Deploying deep neural networks or GANs where an interpretable regularised GLM, GAM, or Monotonic Gradient Boosted Tree achieves comparable out-of-time Gini/AUC violates regulatory parsimony and invites PRA challenge.

**Shiremoot Remediation:** Maintain a **challenger-champion benchmark**. In Pillar A, the calibrated GBDT belief estimator is the champion; a logistic regression baseline is the perpetual challenger. No deployment unless the champion exceeds the challenger by a configurable `delta_min` (default: 0.03 AUC out-of-time) with statistical significance. Pillar C formalises this into the Shiremoot Fairness product line.

### Finding 3 — Synthetic Data Circularity Risk (GANs + IFRS 9 Expected Credit Loss)

**Critique:** Under IFRS 9, Expected Credit Loss (ECL) staging and probability-weighted macro scenarios must be unbiased and supportable. Training risk models heavily on GAN-generated data risks model collapse or hallucinated correlations that distort statutory provisions.

**Shiremoot Remediation:** **Never train statutory accounting/capital models directly on unverified GAN data.** In Slice 9.5 (Shiremoot Stress), GAN trajectories are restricted to out-of-sample adversarial red-teaming, validated against historical crisis stylized facts (fat tails, volatility clustering, cross-asset correlation structure). A hard config flag `allow_gan_in_statutory_training` defaults to `False` and can only be enabled with an explicit SMF-signed waiver logged to the audit trail.

### Finding 4 — QMDP Myopia in Adversarial / Cyber Regimes

**Critique:** Standard QMDP assumes full state observability at `t+1`. In a covert cyber intrusion or slow-moving liquidity run, an adversary exploits that myopia because QMDP undervalues active probing/verification actions.

**Shiremoot Remediation:** Pair QMDP with **explicit active-sensing rules**. When belief entropy `H(b_t) > τ_entropy` persists across consecutive time steps (default: 3), the policy mandates reconciliation checks (e.g., out-of-band cyber verification, reconciliation query against ground-truth feed). The persistence detector is in `qmdp_shielded.py` as the `ActiveSensingDetector` class.

### Finding 5 — Third-Party Concentration & Operational Resilience (PRA SS2/21 + Critical Third Parties CP16/22)

**Critique:** Running RAG embeddings, frontier LLM inference, and vector databases on a single cloud hyperscaler reproduces the exact systemic concentration risk flagged in the BoE 2026 Financial Stability Report.

**Shiremoot Remediation:** **Architect model-agnostic portability from day one.** Pillar A modules are hyperscaler-free (pure Python + numpy + scikit-learn + MAPIE). Pillar B's regulatory RAG (Slice 8.5) uses abstract `EmbeddingProvider` + `VectorStore` interfaces so the deployment can route to AWS/Azure/GCP OR to sovereign/on-premise open-weight models distilled via GRPO (Pillar B.2, lands with Slice 10 Shiremoot Cyber). No lock-in to one hyperscaler.

### Finding 6 — SMF Accountability & Financial Control Segregation (SM&CR)

**Critique:** Under the Senior Managers & Certification Regime (SM&CR), an AI system cannot hold accountability. Automated treasury splitting across FSCS banks without maker-checker payment controls introduces payment-fraud and cut-off accounting errors.

**Shiremoot Remediation:** **Hard-code segregation of duties.** The Shiremoot engine generates proposals (optimal FRN allocation in Pillar D / Slice 11, RAG compliance memos in Pillar B / Slice 8.5, decision-rule outputs in Pillar A / Slice 8), but every material settlement action requires **dual human authorisation** in a maker-checker workflow with daily bank-statement reconciliation. The `supervisory_override.py` module in Pillar A implements the SMF-escalation hand-off interface.

---

## §4 — Research Anchors

### Primary research anchors (own work)

- **Sehgal & Bhatti 2026** — IEEE Cyber-AI 2026 paper (Submission #4554, accepted 18 June 2026): *"Q-MDP: Superposition-Aware State Orchestration for Deterministic Governance of Agentic Systems in Regulated Financial and ESG Infrastructure"* — the Q-MDP framework that underpins Pillar A
- **Shiremoot BoE AI Governance Paper (in prep, Sehgal 2027)** — the forthcoming paper written from the BoE blueprint (QMDP + RAG + GRPO + GANs + ACCA/CA audit layer). Working title: *"Shielded POMDP Governance for Agentic AI in Regulated UK Financial Services: A Deduplicated Retrieval + Verifiable Reasoning + Adversarial Stress Framework Aligned with PRA SS1/23"*. Target venues: Journal of Banking & Finance OR IEEE Cyber-AI 2027 OR BoE Staff Working Papers OR ACM FAccT.
- **SustainGRC Lead Engineer / Data Validation work** (June 2025 – March 2026) — the SSOT validation layer architecture for Scope 1/2/3 ESG data (WRI Aqueduct 4.0 + ThinkHazard 68K records + 231-column consolidation; Physical_Risk_Average aligned CSRD/ISSB/TCFD; SHAP-stable attribution 34% minority-class variance reduction). Provides the deterministic validation engineering foundation that Shiremoot Finance generalises to BoE/PRA FinServ contexts.

### BoE / PRA / FCA regulatory corpora (external anchors)

- **PRA SS1/23** — "Model risk management principles for banks" (May 2023)
- **PRA SS2/21** — "Outsourcing and third party risk management" (March 2021, updated 2024)
- **PRA FS2/24** — "Artificial intelligence in UK financial services" (February 2024)
- **PRA CP16/22** — "Operational resilience: Critical third parties to the UK financial sector" (2022)
- **PRA DP5/22** — AI model risk discussion paper (2022)
- **PRA FS2/23** — Financial stability + AI (2023)
- **Bank of England Financial Stability Report (November 2026)**
- **Bank of England Artificial Intelligence in UK Financial Services (2026)** — biennial survey
- **BoE AI Consortium workshop outputs** — public summaries

### Academic / methodological anchors (external)

- **Littman, M.L., Cassandra, A.R., Kaelbling, L.P. 1995** — *Learning Policies for Partially Observable Environments: Scaling Up*. ICML 1995. **The canonical Q-MDP reference underpinning Pillar A.**
- **IFRS 9** — Expected Credit Loss accounting standard (statutory bias constraint for Finding 3)
- **ISA 315 / ISA 540** — International Standards on Auditing (audit reproducibility baseline for Finding 1)
- **SM&CR** — UK Senior Managers & Certification Regime (SMF accountability baseline for Finding 6)

### Cross-pillar literature (when Pillars B/C land)

- **MeMo (Giannou et al.)** — Memory-as-a-Model, arXiv 2605.15156 (Pillar B deep-dive candidate)
- **GRPO (Shao et al.)** — Group Relative Policy Optimization (Pillar B verifiable reasoning method)
- **WGAN-GP (Gulrajani et al.)** — Wasserstein GAN with Gradient Penalty (Pillar C.2 stress-testing method)
- **TimeGAN (Yoon et al.)** — time-series GAN (Pillar C.2 alternative)
- **Krzyziński et al. 2023** — SurvSHAP(t), time-dependent SHAP for survival models (Pillar C.1 extension)
- **Lei et al. 2018** — Distribution-Free Predictive Inference for Regression (conformal foundation for Pillar A gating)
- **Angelopoulos & Bates 2023** — Conformal Prediction: A Gentle Introduction (production-hardening foundation)

### Removed from scope (moved to Shiremoot Climate, Lane 3)

- Sehgal 2026 arXiv 2606.02604 "Auditable Climate Risk Intelligence from Fragmented ESG Data" — this is a climate anchor, correctly scoped to Lane 3 Shiremoot Climate when Lane 3 planning opens
- DCarbon Climate Risk Intelligence Layer collaboration (with Eglal Hassan) — climate anchor, Lane 3

---

## §5 — Technical Scope (Pillar A MVP)

### Module list (six Pillar A modules under `shiremoot_finance/`)

| Module | Public surface | LoC estimate | Key dependencies |
|---|---|---|---|
| `qmdp_shielded.py` | `ShieldedQMDPController`, `ActiveSensingDetector` | ~250 | `pinkmate.qmdp_formal` |
| `belief_estimator.py` | `CalibratedBeliefEstimator` (GBDT champion), `LogisticBeliefChallenger` | ~300 | sklearn, MAPIE 1.x |
| `conformal_gating.py` | `RegulatoryConformalGate` wrapping `pinkmate.ml.conformal.ConformalScoringWrapper` | ~200 | `pinkmate.ml.conformal`, MAPIE 1.x |
| `regulatory_loader.py` | `ModelInventoryLoader` (SS1/23 model inventory schema), `SyntheticModelInventoryFixture` | ~250 | pydantic v2, pandas |
| `risk_breach_probability.py` | `ConditionalTailRisk` — computes `P(Breach_{t+1} | b_t, a_t)` | ~180 | numpy, scipy.stats |
| `supervisory_override.py` | `SMFOverrideRule`, `MakerCheckerAuthorisation` interface | ~220 | pydantic v2 |

**Total Pillar A implementation: ~1,400 LoC** (within the ~1,500 LoC MVP target).

### Shared foundation (via git submodule `pinkmate/`)

The Shiremoot Finance repository uses the PinkMate repo as a **git submodule** pinned to a specific commit SHA (R1 dependency model locked earlier). This gives us:

- `pinkmate.qmdp_formal` — POMDP tuple, belief update, Q-MDP value iteration, Q-MDP commit rule (Slice 7 PinkMate)
- `pinkmate.ml.conformal.ConformalScoringWrapper` — MAPIE 1.x SplitConformalRegressor wrapper with `confidence_level` API (Slice 7.5 PinkMate)
- `pinkmate.ml.attribution` — K=50 rotated-backgrounds σ_SHAP (Slice 2 PinkMate)
- `pinkmate.ml.drift` — PSI + KL + KS drift sentinels (Slice 7.5 PinkMate)
- `pinkmate.ml.fairness` — Fairlearn demographic parity + equalized odds audits (Slice 7.5 PinkMate)
- `pinkmate.benchmarks.replay_fidelity` — cross-process replay fidelity harness (Slice 3 + Slice 4 PinkMate)

### Dependency pin policy

The submodule is pinned to **commit SHA `91b1da1`** (post-Commit B v2 sharpening) at Slice 8 MVP ship time. Future bumps go through a controlled CI test to ensure Shiremoot's Pillar A tests still pass against the newer PinkMate SHA.

### Repo structure (private, Proprietary)

```
shiremoot-finance/
├── .github/
│   └── workflows/
│       └── ci.yml                    # pytest + ruff + mypy on push/PR
├── docs/
│   ├── shiremoot_finance_slice_8_scope.md   # this doc
│   ├── architecture.md                 # 4-Pillar architecture + Pillar A details
│   ├── shiremoot_thesis.md             # core thesis + 7 research questions
│   ├── shiremoot_compliance_baseline.md # 6 ACCA/CA findings
│   ├── shiremoot_finance_pillar_A_report.md # generated, gitignored
│   └── figures/                        # generated (gitignored)
├── pinkmate/                           # git submodule, pinned to 91b1da1
├── shiremoot_finance/
│   ├── __init__.py
│   ├── qmdp_shielded.py
│   ├── belief_estimator.py
│   ├── conformal_gating.py
│   ├── regulatory_loader.py
│   ├── risk_breach_probability.py
│   └── supervisory_override.py
├── scripts/
│   ├── run_pillar_A_demonstration.py   # end-to-end Pillar A demo
│   └── generate_synthetic_fixtures.py  # SS1/23 model-inventory synthetic data
├── tests/
│   ├── conftest.py                     # canonical_seed fixture (inherited pattern from PinkMate)
│   ├── test_qmdp_shielded.py
│   ├── test_belief_estimator.py
│   ├── test_conformal_gating.py
│   ├── test_regulatory_loader.py
│   ├── test_risk_breach_probability.py
│   ├── test_supervisory_override.py
│   └── test_compliance_baseline_gates.py  # structural tests for the 6 ACCA findings
├── README.md
├── LICENSE
├── CHANGELOG.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── pyproject.toml
├── .gitignore
└── .gitmodules
```

---

## §6 — MVP Deliverables

Everything that ships by end of Slice 8 Lane 2 MVP:

1. **`shiremoot-finance` GitHub repo** (private, Proprietary) — public URL concealed until commercial launch window
2. **LICENSE** (Proprietary text, identical structure to PinkMate LICENSE)
3. **README.md** with:
   - Shiremoot Finance hero framing + semantic positioning paragraph
   - 4-Pillar overview + ACCA Compliance Baseline link
   - Shiremoot Advisory positioning note ("Advisory services layer coming in Slice 12 — part of the Shiremoot product family")
   - Installation instructions (private repo access + submodule init)
   - Quick-start usage example for `ShieldedQMDPController`
4. **`docs/shiremoot_finance_slice_8_scope.md`** (this document) — committed as the authoritative scope artefact
5. **`docs/architecture.md`** with the 4-Pillar architecture diagrams + Pillar A implementation details + module interaction graph
6. **`docs/shiremoot_thesis.md`** carrying the core thesis + 7 research questions (Pillar A Q1-Q2 in-scope, Q3-Q7 out of Slice 8)
7. **`docs/shiremoot_compliance_baseline.md`** reproducing the 6 ACCA/CA findings (shared document across all Shiremoot sub-products)
8. **Pillar A implementation** — 6 modules, ~1,400 LoC
9. **Test suite** — ~40-60 tests on synthetic model-inventory fixtures (see §7)
10. **`docs/shiremoot_finance_pillar_A_report.md`** (generated by `scripts/run_pillar_A_demonstration.py`) — reproducibility-anchored demonstration run with QMDP shielded policy on synthetic SS1/23 scenarios; gitignored
11. **GitHub Actions CI pipeline** (`.github/workflows/ci.yml`) running pytest + ruff + mypy on every push and PR
12. **Standard repo hygiene files from day one:** CHANGELOG.md, CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md

**Commit cadence target:** 1 initial commit for the scaffold + 6 feature commits (one per Pillar A module) + 1 test suite commit + 1 docs commit = ~9 commits across the Slice 8 implementation window.

---

## §7 — Test Plan

### Unit tests per module

| Module | Test count target | Coverage target |
|---|---|---|
| `qmdp_shielded.py` | ~10 tests | 95%+ |
| `belief_estimator.py` | ~8 tests | 95%+ |
| `conformal_gating.py` | ~8 tests | 95%+ |
| `regulatory_loader.py` | ~6 tests | 95%+ |
| `risk_breach_probability.py` | ~6 tests | 95%+ |
| `supervisory_override.py` | ~8 tests | 95%+ |
| **Total unit tests** | **~46** | **95%+** |

### Integration tests (end-to-end Pillar A)

- `test_pillar_A_end_to_end.py` — ~5 tests
- Covers: QMDP → shielded gate → conformal interval → risk breach probability → supervisory override hand-off, on synthetic model-inventory fixtures

### Compliance gate tests (structural enforcement of the 6 ACCA findings)

- `test_compliance_baseline_gates.py` — one test per finding, ~6 tests
  - Finding 1: audit trail completeness — verifies every `.commit()` call logs embedding hash + vector index version + chunk IDs + belief vector + seed + weights SHA + timestamp + caller context
  - Finding 2: champion-challenger delta — verifies `BeliefEstimator` compares against `LogisticBeliefChallenger` on OOT fixtures and rejects deployment if `delta_min` not met
  - Finding 3: statutory-GAN-training guard — verifies `allow_gan_in_statutory_training=False` is the default and raises `ValueError` without explicit SMF-waiver evidence
  - Finding 4: active-sensing persistence detector — verifies `ActiveSensingDetector` triggers reconciliation query after N consecutive high-entropy time steps
  - Finding 5: hyperscaler portability — verifies no direct calls to AWS/Azure/GCP SDKs in Pillar A modules (mypy check + grep assertion)
  - Finding 6: SMF segregation — verifies `supervisory_override.MakerCheckerAuthorisation` requires two distinct authoriser IDs before any material commit

### Synthetic fixtures

Primary fixture generator: `scripts/generate_synthetic_fixtures.py`

Generates a synthetic SS1/23 model-inventory corpus with:
- 500 synthetic models across 5 business units (credit scoring, market risk VaR, operational risk LDA, climate stress, fraud detection)
- Each model has: model ID, business unit, risk tier (1/2/3/4), validation status, last revalidation date, materiality flag, uncertainty metadata
- Synthetic Scope 1/2/3 ESG alignment metadata on the climate-stress models (bridges to future Lane 3 Shiremoot Climate)
- Deterministic under `numpy.random.default_rng(seed=42)` — bit-identical fixtures across test runs

### Optional stretch (if time permits in Slice 8)

Integrate one open-licensed real dataset as a reference anchor — candidates:
- Taiwan Bankruptcy UCI 572 (via `pinkmate.ml.dataset`, already loaded in PinkMate Slice 2)
- X Education Lead Scoring v1 (Zenodo 23791277, CC BY 4.0, already loaded in PinkMate Slice 5.1)

These are repurposed from PinkMate to validate Pillar A on cross-domain data without introducing new data pipelines.

---

## §8 — Documentation Plan

### README hero framing (first paragraph)

> **Shiremoot Finance** is the governance-orchestrated AI platform for **auditable model risk management in Bank of England–regulated financial services**. Shiremoot is the Old English word for the pre-Norman county assembly where English law, Crown tax, and justice were administered at the regional level — the institutional ancestor of modern English magistrates, Crown Courts, and the BoE's regional governance tradition. We built Shiremoot Finance to bring that same institutional standard to AI decisions in UK regulated finance: verifiable, auditable, and aligned to PRA supervisory lineage from day one.

### Secondary positioning (second paragraph)

> Shiremoot Finance aligns to the four core UK regulatory frameworks shaping agentic AI in financial services: **PRA SS1/23** (model risk management), **PRA SS2/21** (operational resilience + third-party risk), **PRA FS2/24** (AI in UK financial services), and **PRA CP16/22** (operational resilience for critical third parties). The Shiremoot architecture rests on four technical pillars — QMDP-shielded policy control, deduplicated regulatory RAG + verifiable reasoning, neural + GAN adversarial stress testing, and FSCS + ACCA-grade treasury governance — all subject to a shared six-finding ACCA/CA Compliance Baseline that applies across every product in the Shiremoot family.

### Tertiary positioning (third paragraph)

> Shiremoot Finance is **Slice 8 Lane 2 MVP** (Pillar A implemented). Sibling products land across the Shiremoot family: **Shiremoot Regulatory** (Pillar B, Slice 8.5 — deduplicated RAG + GRPO verifiable reasoning over BoE/PRA/FCA/EBA corpora), **Shiremoot Fairness** (Pillar C.1, Slice 9 — AIF360 FinServ-grade fairness + challenger-champion neural vs interpretable baselines), **Shiremoot Stress** (Pillar C.2, Slice 9.5 — WGAN-GP crisis generalisation), **Shiremoot Cyber** (Slice 10 — CP16/22 operational resilience), **Shiremoot Treasury** (Pillar D, Slice 11 — FSCS + FRN + ACCA treasury optimiser), and **Shiremoot Advisory** (Slice 12 — BoE/PRA/FCA consulting services wrapping the full product family). See [Shiremoot Advisory (coming Slice 12)](docs/shiremoot_advisory_positioning.md) for consulting engagement information.

### `docs/architecture.md` outline

- §1 System overview + 4-Pillar architecture diagram (ASCII art for text form + optional PNG in `docs/figures/architecture.png` in later housekeeping)
- §2 Pillar A implementation — module interaction graph
- §3 Pillar B scope (deferred, reference-only for cohesive documentation)
- §4 Pillar C.1 + C.2 scope (deferred, reference-only)
- §5 Pillar D scope (deferred, reference-only)
- §6 Shared ACCA/CA Compliance Baseline (six findings, cross-referenced to `docs/shiremoot_compliance_baseline.md`)
- §7 Dependency model (git submodule `pinkmate/` at SHA `91b1da1`)
- §8 Observability + audit trail architecture
- §9 Production deployment considerations (on-premise vs sovereign cloud)

### LICENSE text

Identical structure to PinkMate LICENSE — Proprietary, source-available for evaluation only, no external PRs on core, patent-protection path intact.

### Patent-protection path

- Do NOT open-source the Pillar A core modules
- Do NOT accept external pull requests on `shiremoot_finance/` core modules (contributions accepted ONLY on tests, docs, and scripts via CONTRIBUTING.md policy)
- Keep repo PRIVATE at Companies House until commercial launch window
- Document invention timeline in `CHANGELOG.md` for future patent prior-art defence

---

## §9 — Light Implementation Outline (Day-1 Module Skeletons)

### Module 1 — `qmdp_shielded.py`

**Public surface:** `ShieldedQMDPController`, `ActiveSensingDetector`, `ShieldAction` enum

**Core responsibilities:**
- Accept a `SuperposedBelief` + action-value table from the PinkMate Q-MDP core
- Compute Q-MDP action scores
- Compute Shannon entropy over the belief state
- Compute conditional tail-risk probability (delegating to `ConditionalTailRisk`)
- Apply dual-threshold gating: entropy OR tail risk → override
- Route overrides to `SupervisorOverride.escalate()` with full audit metadata
- Detect persistent high-entropy regimes for active-sensing hand-off

**Key test anchor:** The test suite verifies that a crafted high-entropy belief distribution ALWAYS triggers override, and a crafted low-entropy high-confidence belief ALWAYS commits without override.

### Module 2 — `belief_estimator.py`

**Public surface:** `CalibratedBeliefEstimator` (GBDT champion), `LogisticBeliefChallenger`, `ChampionChallengerVerdict`

**Core responsibilities:**
- GBDT belief estimator trained with focal loss for minority-class robustness (inherits from PinkMate Slice 2 imbalance-aware ML conventions)
- Temperature scaling for post-hoc calibration (Brier score + ECE metrics)
- Logistic regression challenger for SS1/23 Principle 4 parsimony check
- Champion-challenger verdict: deploy ONLY if champion AUC_OOT > challenger AUC_OOT + delta_min (default: 0.03) with bootstrap-CI significance

**Key test anchor:** On synthetic model-inventory fixtures where GBDT and LogReg perform identically (within noise), the champion-challenger verdict MUST reject the GBDT deployment per Finding 2.

### Module 3 — `conformal_gating.py`

**Public surface:** `RegulatoryConformalGate` wrapping `pinkmate.ml.conformal.ConformalScoringWrapper`

**Core responsibilities:**
- Wraps PinkMate's existing MAPIE 1.x SplitConformalRegressor with regulatory-specific tolerance band configuration
- Exposes `commit_iff_lower_bound_ge_theta` rule (inherits from PinkMate Slice 7.5 conservative commit rule)
- Adds regulatory-tier-aware theta: SS1/23 risk-tier 1 (critical) uses stricter theta than risk-tier 4 (immaterial)
- Logs conformal interval alongside commit decision for audit trail (Finding 1)

**Key test anchor:** On SS1/23 synthetic fixtures across all 4 risk tiers, the conformal gate's commit rate follows a monotonically decreasing pattern as risk-tier severity increases (tier 1 strictest).

### Module 4 — `regulatory_loader.py`

**Public surface:** `ModelInventoryLoader`, `ModelInventoryRecord` (pydantic v2), `SyntheticModelInventoryFixture`

**Core responsibilities:**
- Load SS1/23-shaped model inventory data (CSV, Parquet, JSON)
- Validate against `ModelInventoryRecord` pydantic v2 schema (model ID, business unit, risk tier, validation status, materiality flag, uncertainty metadata)
- Synthetic fixture generator for test/CI use (deterministic under seed)
- Audit metadata preservation: each load logs the source file SHA + load timestamp + rows loaded + rows rejected

**Key test anchor:** The pydantic schema MUST reject records missing `model_id`, `risk_tier`, or `materiality_flag`; valid records MUST round-trip through serialization (JSON → load → equality).

### Module 5 — `risk_breach_probability.py`

**Public surface:** `ConditionalTailRisk` with `.compute(belief, action, breach_model)` method

**Core responsibilities:**
- Given a belief state `b_t` and a candidate action `a`, compute `P(Breach_{t+1} | b_t, a)` as a weighted sum over hidden states
- Breach model is pluggable (logistic baseline for Slice 8 MVP; deep temporal breach model in Slice 9)
- Return calibrated probability with uncertainty interval (via PinkMate conformal wrapper)
- Threshold check against `tau_risk` configurable per deployment context

**Key test anchor:** On a synthetic belief where 99% of mass is on a "safe" state and 1% on a "breach" state, the computed `P(Breach)` MUST reflect the 1% minority mass weighted by its per-state breach probability — no silent zeroing of low-probability tails.

### Module 6 — `supervisory_override.py`

**Public surface:** `SMFOverrideRule`, `MakerCheckerAuthorisation`, `OverrideReason` enum

**Core responsibilities:**
- Interface for the Senior Management Function (SMF) escalation hand-off per Finding 6 (SM&CR)
- Dual-authorisation workflow: proposer (maker) + reviewer (checker) with distinct credentials required for any material commit
- Full audit trail logging: who escalated, why (reason enum), when, what the system proposed vs what the human decided
- Timeout policy: if no human review in configurable window (default: 60 seconds for real-time contexts; 24 hours for batch), fall back to deterministic safe default
- Audit-ready export of override decisions to an immutable log store (SQLite for MVP, pluggable for production)

**Key test anchor:** `MakerCheckerAuthorisation.authorise()` MUST reject when the proposer and reviewer share the same ID. The timeout policy MUST fire the deterministic fallback after exactly `timeout_seconds + 1` with no human intervention.

---

## §10 — Pre-Flight Verification Checklist (YOUR actions before repo creation)

**Run all of these in sequence BEFORE the first `git push` of the Shiremoot Finance repo.** Each is cheap and self-service; none requires an attorney.

### A. Domain registration (20 minutes total)

Go to Namecheap.com and register (priority order):

1. **shiremoot.ai** (~£60-100/year) — primary enterprise AI positioning
2. **shiremoot.com** (~£10-15/year) — universal brand anchor + USPTO trademark priority
3. **shiremoot.co.uk** (~£10-15/year) — UK market anchor for BoE audience
4. **shiremoot.finance** (~£40-80/year) — Lane 2 FinServ positioning
5. **shiremoot.consulting** (~£30-50/year) — future Shiremoot Advisory sub-product

Total: **~£150-260/year for full brand protection across 5 TLDs**

### B. Companies House registration (10 minutes)

Go to Companies House online incorporation (`gov.uk/government/organisations/companies-house`) and register:

**"Shiremoot Finance Ltd"** (or your preferred spelling: "Shiremoot Ltd" as holding company + "Shiremoot Finance Ltd" as Lane 2 trading entity)

Companies House incorporation cost: **£50** (standard same-day online incorporation)

SIC code suggestions:
- **62012** — Business and domestic software development
- **62020** — Information technology consultancy activities
- **62090** — Other information technology service activities

Do NOT register SIC 68100/68209 (property) — avoid confusion with the Harrow property firm's Nice class.

### C. GitHub org name check (2 minutes)

Visit `github.com/shiremoot` — if the org is unregistered, create it immediately. If registered, fall back to `karansehgal7/shiremoot-finance` user-scope repo (equally valid for a private repo). We'll default to user-scope for Slice 8 MVP and migrate to org later if preferred.

### D. UK IPO trademark priority search (5 minutes, OPTIONAL but recommended)

Go to `gov.uk/search-for-trademark` and search:
- "Shiremoot" — confirm zero prior UK trademarks (you've already done this via our Batch 26 check)
- "Shiremoot Finance" — same check

This is self-service, zero cost. If you want to file trademark priority immediately, the UK IPO filing costs £170 for Class 9 + £50 each additional class (£50 × 2 = £100 for Class 35 + Class 42). Total: £270 self-filed. Gives you UK trademark priority date from filing moment, globally enforceable via Paris Convention.

**Head-of-product note:** The trademark filing is OPTIONAL for Slice 8 MVP ship. You can defer to Seed-raise brand-cleanup window. But £270 is cheap insurance against a cybersquatter racing you to UK IPO once Shiremoot has any public visibility.

### E. Patent prior-art scan (10 minutes, OPTIONAL)

Go to Espacenet (`worldwide.espacenet.com`) and search:
- "QMDP compliance"
- "Shielded POMDP financial governance"
- "Shannon entropy handback regulatory AI"

Zero relevant hits expected. This establishes your prior-art timeline for future patent filings (see §8 patent-protection path).

### F. Repo creation command sequence

Once A-C are complete, run the PowerShell sequence (next section in the delivery).

---

## Appendix A — Deferred items for future housekeeping (not Slice 8 blocking)

### Lane 2 deferred items

- **Housekeeping v7 on PinkMate repo** — scheduled between camera-ready submission and Shiremoot Finance Slice 8 implementation ship. Scope: README hero rewrite + commit σ_calibration + survival training reports + architecture_overview.png + CONTRIBUTING.md + performance-ceiling one-liner in README
- **PinkMate commercial product pivot** — the PinkMate research artefact brand stays as-is (different Nice class from Samir Ali's PINKMATE LTD retail company). When commercializing B2B GTM product under a separate brand, run a Shiremoot-equivalent naming exercise OR extend the Shiremoot family (e.g., "Shiremoot GTM")
- **Second paper publication** — "Shielded POMDP Governance for Agentic AI in Regulated UK Financial Services" draft starts in dead time between Khawar's IEEE camera-ready review + Shiremoot Finance Slice 8 implementation

### Lane 3 — Shiremoot Climate family (future company #3 under shared Shiremoot parent brand)

**Parent-brand strategy:** Lane 3 operates under the shared **Shiremoot** parent brand (same institutional-governance lineage as Lane 2), consistent with KS's three-company spin-out strategy. **Shiremoot Climate** is a separate Companies House legal entity (e.g., "Shiremoot Climate Ltd") with its own private repo (`karansehgal7/shiremoot-climate`), its own slice cadence (**independent Lane 3 slice numbering** — NOT continuous with Lane 2's Slice 8/8.5/9/9.5/10/11/12), and its own commercial roadmap targeting the Chief Sustainability Officer + ESG Risk + Physical Climate Risk buyer personas.

**Lane 3 Shiremoot Climate planned sub-product family:**

- **Shiremoot Climate Core** (Lane 3 Slice 1 MVP equivalent) — PRA SS3/19 physical climate financial risk anchor + ESG fragmented-data orchestration + Scope 1/2/3 SSOT validation layer + physical climate hazard scoring. **Research anchors:** Sehgal 2026 arXiv 2606.02604 "Auditable Climate Risk Intelligence from Fragmented ESG Data: Deterministic Orchestration and Imbalance-Aware Learning for Scope 1-3 Validation" + SustainGRC Lead Engineer / Data Validation work (June 2025 – March 2026: SSOT validation layer for Scope 1/2/3 ESG data + WRI Aqueduct 4.0 + ThinkHazard 68K-record consolidation + 231-column hazard-data processing + Physical_Risk_Average methodology aligned CSRD/ISSB/TCFD) + DCarbon Climate Risk Intelligence Layer collaboration (partnership with Eglal Hassan, ESG Innovation Director at DCarbon Global) + the Salesforce–Climate-KIC Roundtable technical speaker role on AI Transparency in Regulated ESG Infrastructure
- **Shiremoot Climate Scope3** (Lane 3 Slice 2) — supply-chain-specific Scope 3 methodology (vendor emissions attribution + boundary-condition handling + synthetic completeness scoring); builds on the Scope 1/2/3 SSOT foundation from Core
- **Shiremoot Climate Transition** (Lane 3 Slice 3, candidate) — transition-risk modelling (stranded-asset valuation adjustment + policy-scenario stress testing + TCFD transition-risk disclosure automation)
- **Shiremoot Climate CSRD** (Lane 3 Slice 4, candidate) — CSRD/ISSB/TCFD reporting automation + double-materiality assessment
- **Shiremoot Climate Advisory** (Lane 3 Slice N, candidate) — sibling to Shiremoot Advisory for CSO/ESG officer buyer-persona engagements. May consolidate into a single unified Shiremoot Advisory practice spanning both lanes later.

**Lane 3 ACCA/CA Compliance Baseline:** inherits the same 6-finding baseline as Lane 2 Shiremoot Finance but with climate-specific regulatory layering (SS3/19 for climate FS risk + CSRD + ISSB + TCFD + CP16/22 cyber-resilience dimension for climate-data integrity).

**Lane 3 technical foundation:** uses the same shared PinkMate submodule foundation (Q-MDP + conformal production hardening + σ_SHAP attribution stability + imbalance-aware ML + Fairlearn fairness audits + drift sentinels) via R1 or R4 (potential `shiremoot-core` extraction once both Lane 2 and Lane 3 are consuming the same core modules — see §5 Flag 3).

**Lane 3 timing (honest head-of-product rec):** Lane 3 planning session is NON-BLOCKING and should NOT start until Lane 2 has ≥2 slices shipped (Shiremoot Finance Slice 8 Commit 10 + Shiremoot Regulatory Slice 8.5 Commit 10). Realistic start window: **~2-3 months from now** (early March 2027). Rationale: solo-founder attention is the scarcest resource, and context-switching between two companies before Lane 2 has commercial traction momentum dilutes both.

**Lane 3 brand register:** Shiremoot's "pre-Norman county assembly where Crown law was heard, taxes levied, and justice administered" etymology applies equally well to climate governance — the shire-moot administered Crown climate obligations (grazing rights, water rights, forest management) alongside financial and criminal obligations. The institutional governance lineage holds across both finance and climate contexts, which is why the shared Shiremoot parent brand is the right call.

---

## Appendix B — Honest Head-of-Product Flags (transparent risk register)

### Flag 1 — Shiremoot name has minor Tolkien + "moot" ambiguity

The Tolkien "The Shire" association and modern slang "moot = irrelevant" are both minor but real. Mitigation: lead every pitch with the full etymological framing (shire + moot = county assembly from pre-Norman England). BoE/PRA audience is legally trained and will process "moot" positively (moot court context). Palantir's precedent proves fantasy-adjacent brand associations don't block $100B enterprise success when backed by strong product + positioning.

### Flag 2 — git submodule dependency on PinkMate has coupling risk

Shiremoot Finance depends on PinkMate's `pinkmate.qmdp_formal` + `pinkmate.ml.conformal` + `pinkmate.ml.attribution` modules via git submodule at SHA `91b1da1`. If PinkMate's API evolves (e.g., breaking changes to `SuperposedBelief` dataclass), Shiremoot inherits breakage. Mitigation: pin specific SHA, bump via CI gate that re-runs Shiremoot Pillar A tests against newer PinkMate SHAs before merge.

### Flag 3 — `clarum-core` extraction may accelerate once Lane 3 Shiremoot Climate planning opens

Once Lane 3 Shiremoot Climate planning opens, the shared Q-MDP + conformal + σ_SHAP foundation will be needed by Lane 2 AND Lane 3. At that point, extracting `shiremoot-core` as a separate shared foundation repo makes sense (option R4 from our repo-strategy evaluation). For Slice 8 MVP, the single-submodule approach stays simpler.

### Flag 4 — Companies House registration timing

If you register "Shiremoot Finance Ltd" at Companies House BEFORE securing the domains, a cybersquatter could grab shiremoot.* domains the moment your filing becomes public. Recommended sequence: register domains FIRST (step A), then Companies House (step B).

### Flag 5 — SM&CR SMF accountability requires a real human SMF holder

The `supervisory_override.py` module interfaces with an SMF holder. For the MVP (your solo dev + synthetic fixtures), the SMF holder is you. For production deployment at a bank, the SMF holder is a real named individual registered with the FCA Senior Managers regime. Document this in the deployment guide.

### Flag 6 — ACCA/CA Compliance Baseline is a shared document, not Slice 8–specific

The 6 findings apply across ALL Shiremoot sub-products. Each sub-product (Shiremoot Regulatory, Fairness, Stress, Cyber, Treasury, Advisory) MUST pass the same baseline. The `shiremoot_compliance_baseline.md` is a cross-product governance artefact — treat it as such in future sub-product scope docs.

---

## Appendix C — Change log

| Date | Change |
|---|---|
| 1 Dec 2026 | v1 — Initial scope lock after 26 naming batches + 7-pillar blueprint stress-test. Shiremoot locked as parent brand; Shiremoot Finance = Lane 2 Slice 8 MVP. |

---

**End of scope doc.**
