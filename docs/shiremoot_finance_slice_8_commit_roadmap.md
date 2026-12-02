# Shiremoot Finance — Lane 2, Slice 8: Commits 2–10 Implementation Roadmap

**Version**: 2.2 (2026-12-02)
**Supersedes**: 2.1 — audit revision integrating the full Shiremoot Finance product family restatement (Cyber Slice 10 + Treasury Slice 11 + Advisory Slice 12 + MeMo Prior-Art Scan micro-slice) that was partially missed in v2.1
**Prior supersedes**: 2.1 restored full Actor + Critic detail for Commits 4, 6, 7, 8, 10; 2.0 integrated KS's published research lineage (arXiv 2605.14067, MSc dissertation BUSN9860 Kent Business School)
**Companion document to**: `docs/shiremoot_finance_slice_8_scope.md`
**Status**: Planning artefact — authoritative for Slice 8 implementation
**Applies to**: Commits 2 through 10 of Lane 2 Slice 8
**Pillar in scope**: **A (QMDP + Conditional Probability)** — Pillars B / C.1 / C.2 / D reserved for Slices 8.5 / 9 / 9.5 / 10 respectively
**Compound evidence targets**: RAEng Route 4 re-application (Jan 2027 window), PhD narrative, IEEE Cyber-AI 2026 camera-ready sibling artefact
**Authoring discipline**: RAG-optimisation lens (citation faithfulness, deduplication, temporal correctness) + actor-critic structure (every commit = Actor build spec + Critic falsifiable metric) + CRISP-DM methodological spine + established imbalance-aware ML research lineage

---

## §0. Version 2.0 change log

| Version | Change area | Delta |
|---|---|---|
| v1.0 → v2.0 | Research lineage | **NEW §2.5** — explicit citation and integration of arXiv 2605.14067 + MSc dissertation (BUSN9860 Kent Business School 2022/2023) as foundational prior work |
| v1.0 → v2.0 | Methodological framing | CRISP-DM named as the enduring methodological spine alongside actor-critic rigor |
| v1.0 → v2.0 | Hypotheses | **NEW H5 + H6** — minority-class recall under imbalance + stacked-ensemble improvement vs single-model baseline |
| v1.0 → v2.0 | Commit 3 | Significantly expanded — SMOTE integration, stacked-ensemble champion-challenger, overfitting guard, PyTorch NN challenger variant |
| v1.0 → v2.0 | Commit 5 | **NEW** — `KaggleBankruptcyBenchmarkLoader` for reproducibility against the published research baseline |
| v1.0 → v2.0 | Commit 9 | **NEW H5 + H6 tests** on Kaggle benchmark + dissertation reproduction |
| v1.0 → v2.0 | §4 Dependency DAG | Updated to reflect SMOTE + stacking data flow |
| v1.0 → v2.0 | §7 Research integrity | **NEW §7.6** — Research lineage reproducibility commitment |
| v2.0 → v2.1 | Commit 4, 6, 7, 8, 10 | Full Actor + Critic + commit-message-template detail restored (v2.0 had used "as v1" shorthand for space) |
| v2.1 → v2.2 | **§2 roadmap tree** | **UPDATED Lane 2 slice positions** — Shiremoot Cyber added at Slice 10 (NEW), Shiremoot Treasury moved to Slice 11 (was Slice 10), Shiremoot Advisory added at Slice 12 (NEW), Shiremoot Fairness + Shiremoot Stress explicitly named at Slice 9 + 9.5, MeMo Prior-Art Scan Slice 8.μ micro-slice added between Slice 8 and Slice 8.5 |
| v2.1 → v2.2 | **§2 roadmap tree** | **ADDED** market distinction paragraph (Shiremoot Finance CRO/MRM buyer vs Shiremoot Climate CSO/ESG buyer) |
| v2.1 → v2.2 | **§1.4 non-scope table** | **UPDATED** — Q7 moved from Slice 10 to Slice 11; MeMo scan micro-slice row added; Cyber Slice 10 row added; shiremoot-core extraction R4 trigger row added; Advisory Slice 12 row added |
| v2.1 → v2.2 | **NEW §2.6** | Shiremoot Finance product family full positioning — 5 subsections: (1) MeMo Prior-Art Scan micro-slice, (2) Shiremoot Advisory structure, (3) market distinction CRO vs CSO, (4) research artefact lineage Climate line vs Finance governance line, (5) shiremoot-core R4 extraction decision |
| v2.1 → v2.2 | **§11 non-scope reminders** | Restructured to mirror the full product family — now §11.1 through §11.7 covering MeMo scan, Regulatory, Fairness, Stress, Cyber (NEW), Treasury (relocated), Advisory (NEW) |

---

## §1. Executive summary — the research framing

### §1.1 What Slice 8 proves (falsifiable, BoE-grade)

Slice 8 is the empirical reference deployment that answers **two Pillar A research questions** as laid out in the Lane 2 4-Pillar / 7-Question research framework:

- **Q1 — Uncertainty-Gated Handback**: Under partial observability and non-stationary market or cyber regime shifts, can a QMDP controller coupled with calibrated conditional tail-risk probabilities `P(Breach_{t+1} | b_t, a_t)` determine a mathematically justified threshold for deterministic human escalation to a Senior Management Function (SMF) holder?
- **Q2 — QMDP Myopia in Adversarial Regimes**: To what extent does standard QMDP's one-step observability assumption fail during covert cyber-telemetry poisoning or slow-moving liquidity runs, and does an entropy-penalised active-sensing wrapper restore safe policy convergence?

Both questions are answered through an executable artefact (code + tests + report) rather than a narrative paper alone. This preserves auditability and lets external reviewers reproduce the result from the shipped SHA.

**The treatment arm's belief-and-risk modelling layer IS the direct continuation of KS's published arXiv 2605.14067 research programme**, adapted from standalone bankruptcy prediction into a shielded-controller context. The dissertation's finding that SMOTE + stacked ensemble was decisive for minority-class recall becomes a non-negotiable architectural requirement here, because bank-failure events in SS1/23-shaped real-world portfolios exhibit the same ~3% minority-class structure as the Kaggle `fedesoriano/company-bankruptcy-prediction` dataset the arXiv paper benchmarks against.

### §1.2 Falsifiable success criteria for Slice 8 SHIPPED

The Slice 8 SHIPPED tag is only applied when every criterion below is empirically demonstrated. H1–H4 are evaluated on the synthetic SS1/23-shaped scenario generated by `regulatory_loader.py`'s `SyntheticModelInventoryFixture` (deterministic, seed=42). **H5 + H6 are NEW in v2 and are evaluated on the Kaggle `fedesoriano/company-bankruptcy-prediction` benchmark** (loaded via the new `KaggleBankruptcyBenchmarkLoader`), which gives direct reproducibility against the published research baseline.

| ID | Research question | Baseline (control arm) | Treatment (shielded arm) | Metric | Target | Where measured |
|----|-------------------|------------------------|--------------------------|--------|--------|----------------|
| H1 | Q1 | Static-threshold rule-based gate at θ = 0.5 | Shielded QMDP + tier-aware conformal gate | Tail-breach reduction vs baseline | **≥ 40%** | `tests/integration/test_h1_tail_breach_reduction.py` |
| H1′ | Q1 | Static-threshold rule-based gate | Shielded QMDP + tier-aware conformal gate | False-escalation rate | **≤ 10%** | `tests/integration/test_h1_false_escalation.py` |
| H2 | Q2 | Vanilla QMDP (no active sensing) | QMDP + entropy-penalised active-sensing wrapper | Policy convergence under poisoning attack | **≥ 25% faster convergence** under covert telemetry drift | `tests/integration/test_h2_active_sensing.py` |
| H3 | Q1 + Q2 | n/a — intrinsic calibration | Final MVP stack | Expected Calibration Error (ECE) | **≤ 0.05** on 20-bin reliability diagram | `tests/calibration/test_ece_bound.py` |
| H4 | Q1 + Q2 | n/a — intrinsic calibration | Final MVP stack | Brier Score | **≤ 0.15** on held-out synthetic breach events | `tests/calibration/test_brier_bound.py` |
| **H5 (NEW)** | **Imbalance-aware ML continuity with arXiv 2605.14067** | **Same stacked ensemble WITHOUT SMOTE, trained on the imbalanced Kaggle fixture** | **SMOTE-rebalanced stacked ensemble (`BeliefEstimator` with `method="stacked+smote"`)** | **Minority-class (bankrupt) recall** | **≥ 0.95** on held-out Kaggle test split | **`tests/integration/test_h5_minority_recall_kaggle.py`** |
| **H6 (NEW)** | **Stacked-ensemble improvement over single-model baseline** | **GradientBoostingClassifier alone (dissertation Table — single Gradient Boost testing F1 = 0.9456)** | **Stacked ensemble: Bagging + AdaBoost + Gradient Boost + optional PyTorch NN** | **Macro-averaged F1 delta** | **≥ +0.02 absolute (≥ 2pp improvement)** on same Kaggle split | **`tests/integration/test_h6_stacked_delta.py`** |

The thresholds above are explicitly calibrated against (i) the Lane 2 Pillar A falsifiability table in the attached research framework and (ii) the dissertation's observed stacked-ensemble result (F1 ≈ 0.98 vs Gradient Boost alone F1 ≈ 0.9456 ≈ 0.034 absolute gap — H6's ≥ 0.02 target is a disciplined, achievable floor).

Any failure to meet H1, H1′, H5 or H6 blocks the Slice 8 SHIPPED tag and triggers an actor-critic review commit (see §9).

### §1.3 Why this matters to the BoE (and to RAEng / PhD evidence)

Q1 directly addresses the BoE AI Consortium's **core open blocker**: proving when an autonomous financial agent must stop acting and hand control back to an SMF holder *before* a breach occurs. Static rule-based thresholds (the current regulated-firm default) cannot respond to non-stationary regime shifts. Uncalibrated RL does respond but cannot be audited. A **Shielded QMDP controller with calibrated conditional tail-risk** is the only one of the three that is both responsive and auditable.

Q2 addresses the **first mathematical weakness a PRA validator or external model reviewer will attack**: QMDP's one-step observability assumption. An entropy-penalised active-sensing wrapper is the proposed treatment; Slice 8 Commit 8 is where it gets implemented and tested against adversarial telemetry-poisoning scenarios.

**H5 + H6 (new in v2)** matter because bank-failure prediction in SS1/23 real-world portfolios is a minority-class problem — rare but catastrophic. The BoE Financial Stability Report (November 2026) explicitly identifies minority-event recall as a priority for AI model validation. Replicating arXiv 2605.14067's finding (that SMOTE + stacked ensemble is decisive) inside a shielded-QMDP context extends the published research with regulatory governance, which is novel and publishable.

For RAEng Route 4 (Jan 2027 window) and PhD narrative, Slice 8 contributes:
- A second peer-reviewable reference deployment (sibling to PinkMate at SHA `91b1da1`)
- Direct alignment with BoE AI Consortium research priorities (not a self-chosen problem)
- A falsifiable empirical claim that reviewers can reproduce
- **Direct continuity with arXiv 2605.14067** — the Slice 8 benchmark IS a reproduction-plus-extension of the published result
- Compound evidence of sole-creator research maturity across Lane 1 + Lane 2

### §1.4 What Slice 8 explicitly does NOT do

To keep scope disciplined and prevent slice-creep, the following are reserved for later slices and must not leak into any Commit 2–10:

| Research question / concern | Pillar / dimension | Reserved for | Explicit exclusion rationale |
|-------------------|--------|--------------|------------------------------|
| MeMo prior-art landscape survey | B (prep) | **Slice 8.μ (micro-slice)** | Between Slice 8 ship and Slice 8.5 impl start — feeds Part B architecture decision; deliverable is `docs/memo_landscape_scan.md` only, no code |
| Q3 (RAG citation faithfulness) | B | Slice 8.5 (Shiremoot Regulatory) | Requires MeMo vs dense-RAG architectural decision — see Part B companion doc `shiremoot_finance_slice_8_5_memo_decision.md` |
| Q4 (GRPO vs SFT for auditability) | B | Slice 8.5 (Shiremoot Regulatory) | Depends on Q3 architecture choice |
| Q5 (Neural vs GBDT/GLM challenger-champion deep-dive) | C.1 | Slice 9 (Shiremoot Fairness) | Slice 8 handles the lightweight PyTorch-NN challenger as an *option*; the full AIF360 fairness audit integration (~1.5–2 GB TF dependency chain) is deferred to Slice 9 |
| Q6 (WGAN-GP synthetic crisis generalisation) | C.2 | Slice 9.5 (Shiremoot Stress) | Blocked by Q5 completion for baseline GBDT comparison |
| **CP16/22 Critical Third Parties + SS2/21 operational resilience** | **Cyber / operational dimension** | **Slice 10 (Shiremoot Cyber, NEW)** | **Distinct research line (concentration risk, incident response, exit planning) — NOT a Pillar A/B/C/D extension** |
| **shiremoot-core extraction (R4 dependency decision)** | **Architecture** | **Slice 10 trigger point** | **R1 git submodule works for Slice 8-9.5; by Slice 10 the duplication pattern across sub-products becomes clear enough to justify a shared `shiremoot-core` package. Don't pre-architect until the pattern demands it (YAGNI).** |
| Q7 (FSCS treasury constrained optimisation) | D | **Slice 11 (Shiremoot Treasury)** | Requires FRN/FSCS data pipeline + MIP solver integration + ISA 315 / ISA 540 audit replay infrastructure |
| **Shiremoot Advisory services layer (methodology + engagements + references + deliverable templates)** | **Services** | **Slice 12 (Shiremoot Advisory, NEW)** | **Not primarily code — methodology decks, engagement playbooks, reference-implementation demos calling Shiremoot Finance / Regulatory / Fairness / Stress / Cyber / Treasury APIs. In Slice 8 timeframe, exists only as a positioning note in `README.md`: "Shiremoot products are designed to anchor BoE/PRA advisory engagements via the forthcoming Shiremoot Advisory module."** |

Any PR touching these topics during Commits 2–10 is rejected at review.

---

## §2. 4-Pillar roadmap framing — Slice 8 position in the compound programme

```
Lane 2 — Shiremoot Finance product family             Target ship window
├── Slice 8      Shiremoot Finance Core (Pillar A)      ← CURRENT (Dec 2026 – Jan 2027)
│                 Q1 + Q2 (+ H5 + H6) — QMDP shielded policy + ACCA/CA
│                 Compliance Baseline + framework scaffold + thesis
│
├── Slice 8.μ    MeMo Prior-Art Scan (micro-slice, NEW)       Jan 2027 – Feb 2027
│                 docs/memo_landscape_scan.md — MIT paper +
│                 Berkeley derivative + HuggingFace hub survey;
│                 feeds Slice 8.5 architecture decision (Part B)
│
├── Slice 8.5    Shiremoot Regulatory (Pillar B)              Feb 2027 – Mar 2027
│                 Q3 + Q4 — MeMo (or dense-RAG + MMR) + GRPO
│                 verifiable reasoning over PRA/FCA/EBA/BoE corpus
│
├── Slice 9      Shiremoot Fairness (Pillar C.1)              Mar 2027 – Apr 2027
│                 Q5 — AIF360 FinServ-grade fairness audit +
│                 full challenger-champion neural vs interpretable
│
├── Slice 9.5    Shiremoot Stress (Pillar C.2)                May 2027 – Jun 2027
│                 Q6 — WGAN-GP crisis generalisation + synthetic
│                 stress testing (LDI 2022, 2008 GFC, 2020 COVID)
│
├── Slice 10     Shiremoot Cyber (NEW)                        Jul 2027 – Aug 2027
│                 CP16/22 Critical Third Parties + SS2/21
│                 operational resilience dimension. ALSO
│                 shiremoot-core extraction decision point (R4)
│
├── Slice 11     Shiremoot Treasury (Pillar D)                Sep 2027 – Oct 2027
│                 Q7 — FSCS + FRN + ISA 315 / ISA 540 +
│                 treasury allocation optimiser (£120k cap guard)
│
└── Slice 12     Shiremoot Advisory (services layer)          Nov 2027 – Dec 2027
                  Methodology + engagements + references +
                  compliance-baseline + deliverable templates.
                  Not primarily code — consumes other Shiremoot
                  sub-products as dependencies

Lane 3 — Shiremoot Climate                                    Planning opens
├── Slice 1+     Shiremoot Climate Core (SS3/19 anchor)       ~Mar 2027 (post-8.5)
│                 Research lineage: arXiv 2606.02604 + DCarbon +
│                 SustainGRC Scope 1/2/3 SSOT
├── Slice ...    Shiremoot Climate Scope3                     TBD
└── Slice ...    Shiremoot Climate Transition / CSRD / Advisory   TBD
```

**Market distinction (buyer persona)**:
- **Shiremoot Finance** family → sells to CRO + Model Risk Management + Compliance (SS1/23 territory). Procurement cycle anchored on regulatory capital, MRM frameworks, ICAAP/ILAAP.
- **Shiremoot Climate** family → sells to CSO + ESG + Physical Climate Risk (SS3/19 territory). Procurement cycle anchored on climate-stress testing, ISSB/CSRD disclosures, Scope 1/2/3 reporting.
- These are STRUCTURALLY DIFFERENT buyers with different budgets, different champions, different sales motions. Shared parent brand ("Shiremoot") carries cross-family trust; sub-product branding carries category-fit signal.

Each slice has its own git tag (e.g. `slice-8-shipped`, `slice-8.5-shipped`) which becomes the compound evidence anchor for RAEng / PhD / peer-review verification.

---

## §2.5 Research lineage — prior work Slice 8 builds on directly (NEW IN v2)

Slice 8 does not start from zero. It is the regulatory-governance continuation of a two-artefact published lineage. Every architectural choice in Commits 2–10 traces to one of these:

### §2.5.1 arXiv 2605.14067 — Comparative Evaluation of ML Approaches for Minority-Class Financial Distress Prediction Under Class Imbalance Constraints and SMOTE Sampling

**Sole author**: Karan Sehgal
**Published**: 2026 (arXiv preprint)
**Relevance to Slice 8**:
- Established that SMOTE (Synthetic Minority Over-sampling Technique) is the pivotal intervention for financial distress prediction under ~3% minority-class imbalance
- Demonstrated that a stacked ensemble (Bagging + AdaBoost + Gradient Boost + Neural Network) yields the top performance (F1 ≈ 0.98) vs single-model baselines
- Established the dataset reference point: Kaggle `fedesoriano/company-bankruptcy-prediction` (6,819 × 96, ~3.2% minority class)
- Established Random Forest feature-importance analysis as the baseline interpretability layer

**Direct application in Slice 8**:
- `belief_estimator.py` default `method = "stacked+smote"` (Commit 3)
- `KaggleBankruptcyBenchmarkLoader` (Commit 5) reproduces the exact arXiv benchmark
- H5 (minority-class recall ≥ 0.95) + H6 (stacked-ensemble F1 delta ≥ +0.02) formalise the dissertation's empirical finding as falsifiable Slice 8 hypotheses
- Feature-importance export via Random Forest included in Commit 5 alongside the Pydantic record validators

### §2.5.2 MSc dissertation — "Predicting Bankruptcy in Firms: An Analysis of Business Analytics and Machine Learning Techniques"

**Author**: Karan Sehgal (ks849)
**Institution**: Kent Business School, University of Kent
**Module**: BUSN9860 Business Analytics Research Project (2022/2023)
**Relevance to Slice 8**:
- Established CRISP-DM as the methodological spine for every empirical workstream — Slice 8's commit sequence mirrors CRISP-DM phases (Data Understanding → Preparation → Modelling → Evaluation → Deployment)
- Catalogued the comparative performance of 8+ models (Logistic Regression, Naïve Bayes, SVM, Decision Tree, Random Forest, Bagging Classifier, AdaBoost, Gradient Boost, PyTorch NN) — providing an empirical hierarchy Slice 8's champion-challenger picks from
- Demonstrated the overfitting risk of ensemble models (Decision Tree: train 100% / test 95.8%; Random Forest: train 100% / test 97.9%) — Slice 8 adds explicit train-test delta monitoring to prevent this
- Established feature importance as the interpretability bridge (ROA, Net Income/Total Assets, Debt Ratio, etc.) — mapped into Slice 8's `regulatory_loader.py` feature categorisation

**Direct application in Slice 8**:
- CRISP-DM phase labels appear in commit messages (e.g. Commit 5 = Data Preparation phase, Commit 9 = Evaluation phase)
- Overfitting guard in `belief_estimator.fit()` (train-test F1 delta ≤ 0.05 invariant; Commit 3 critic)
- Managerial recommendations §5.2 of the dissertation (hybrid models, SHAP interpretability, continuous monitoring) are directly mirrored in Slice 8's architecture (champion-challenger + σ_SHAP + drift sentinels)

### §2.5.3 PinkMate (Lane 1) reference deployment at SHA `91b1da1`

**Role**: The Q-MDP paper reference implementation. Slice 8 consumes this as a git submodule (established in Commit 1) and uses:
- `pinkmate.qmdp_formal.SuperposedBelief` as the belief type in all Pillar A modules
- `pinkmate.ml.conformal.ConformalScoringWrapper` as the conformal-prediction primitive wrapped by `RegulatoryConformalGate`
- `pinkmate.ml.ensemble` as the ensemble primitive extended by `BeliefEstimator.method = "stacked"` paths

### §2.5.4 Dependency reciprocity

Any change to the pinkmate submodule's public interface (Commit 1's pin at `91b1da1`) requires a controlled Slice 8 re-evaluation before the pin is bumped — see §10 (observability + surveillance) and §7.6 (research lineage reproducibility).

---

## §2.6 Shiremoot Finance product family — full positioning (NEW IN v2.2)

Slice 8 is the Pillar A entry point of a planned 8-product family that compounds across the next ~12 months.

### §2.6.1 MeMo Prior-Art Scan — Slice 8.μ micro-slice

The scoping bridge between Slice 8 (Pillar A) and Slice 8.5 (Pillar B).

| Attribute | Detail |
|---|---|
| **Slice ID** | 8.μ (Greek micro) — not a full slice, a research-only scoping artefact |
| **Deliverable** | `docs/memo_landscape_scan.md` in the `shiremoot-finance` repo |
| **Scope** | (i) MeMo arXiv 2605.15156 ("Memory-as-a-Model") deep-read of mechanism, limits, benchmarks. (ii) Survey of Berkeley derivative work + any follow-on papers citing MeMo. (iii) HuggingFace model-hub audit of any released MeMo weights or reference implementations. (iv) Decision matrix: build on existing weights / build from scratch / defer / replace with dense-RAG + MMR reranker. |
| **Timing** | Between Slice 8 SHIPPED tag (late Jan 2027) and Slice 8.5 implementation kickoff (mid-Feb 2027). "Warm-up" research work after Slice 8 ships |
| **Output feeds** | Part B companion doc `docs/shiremoot_finance_slice_8_5_memo_decision.md`; the two docs are different artefacts (scan is landscape, decision is architecture choice) |
| **Your implementation time** | 1–2 focused days of reading + synthesis |
| **Model recommendation** | Cross-paper literature synthesis is where frontier models (Opus 5.5 / Fable 5.2) genuinely outperform Opus 4.7. Worth switching Claude model for this specific micro-slice — not for any Slice 8 Commit 2-10 implementation work (where Opus 4.7 performs equivalently) |
| **Non-deliverable** | Does NOT contain any code, any Part B decision, or any production-architecture commitment |

### §2.6.2 Shiremoot Advisory — Slice 12 services layer

The services layer wrapping all other sub-products for BoE/PRA/FCA advisory engagements.

**Structure** (when it ships at Slice 12):

| Directory | Content |
|---|---|
| `methodology/` | Q-MDP agentic AI oversight methodology deck + explanatory docs |
| `engagements/` | Engagement playbook templates (discovery, assessment, remediation roadmap) |
| `references/` | Reference-implementation demos that CALL Shiremoot Finance / Regulatory / Fairness / Stress / Cyber / Treasury APIs (not re-implementations) |
| `compliance-baseline/` | Mirrored copy of the 6 ACCA/CA findings as audit checklist |
| `deliverable-templates/` | Deliverable templates for BoE / PRA / FCA engagements (board reports, SMF briefings, remediation plans) |

**Non-structure** (what it is NOT):
- Not a core ML code repo — zero duplication of QMDP / RAG / GRPO / GAN logic
- Not a hosted platform — consumes other Shiremoot sub-products as dependencies, does not re-host them
- Not a Pillar — Pillars A/B/C/D are the technical research axes; Advisory is the orthogonal services axis

**Near-term commitment (Slice 8 window)**: Shiremoot Advisory exists ONLY as a one-line positioning note in `README.md`:

> "Shiremoot products are designed to anchor BoE/PRA advisory engagements via the forthcoming Shiremoot Advisory module (Slice 12)."

This is added as part of Slice 8 Commit 10's README update.

### §2.6.3 Market distinction — why Shiremoot Finance ≠ Shiremoot Climate

UK FinServ organisation structure has structurally separate functions with separate budgets:

| Function | Buyer | Regulatory anchor | Procurement cycle |
|---|---|---|---|
| **Shiremoot Finance** sub-products | CRO + Model Risk Management + Compliance | SS1/23 (MRM), FS2/24 (AI in UKFS), SS2/21 (Op Res), CP16/22 (CTP), SM&CR | Model risk framework, ICAAP/ILAAP cycle |
| **Shiremoot Climate** sub-products | CSO + ESG + Physical Climate Risk | SS3/19 (Climate), ISSB / CSRD / TCFD | Climate stress testing, disclosure cycle |

These are DIFFERENT buyers with DIFFERENT budgets, DIFFERENT champions, DIFFERENT sales motions. Shared parent brand ("Shiremoot") carries cross-family trust; sub-product branding carries category-fit signal.

Patent/IP implication: QMDP shielded policy + regulatory RAG + GRPO verifiable reasoning + GAN stress testing is domain-agnostic. It applies to any AI governance problem in regulated finance (credit, market, operational, cyber, climate). If patented under Shiremoot Finance, it should NOT be contaminated with climate-specific ESG fragmentation IP. Those are two different patentable inventions — one per lane.

### §2.6.4 Research artefact lineage — Climate line vs Finance governance line

KS's existing published research splits naturally into two independent lines that map to two different Shiremoot lanes:

| Line | Publications | Shiremoot lane |
|---|---|---|
| **Climate line** | arXiv 2606.02604 ("Auditable Climate Risk Intelligence from Fragmented ESG Data") + DCarbon Climate Risk Intelligence Layer work (via SustainGRC) + SustainGRC Scope 1/2/3 SSOT (shipped Mar 2026) | **Lane 3: Shiremoot Climate** (SS3/19 anchor) |
| **Finance governance line** | arXiv 2605.14067 (Comparative Evaluation of ML for Minority-Class Financial Distress) + IEEE Cyber-AI 2026 paper #4554 (Q-MDP + σ_SHAP, accepted June 2026) + future BoE AI Governance paper to be drafted from the Q1 + Q2 + H5 + H6 Slice 8 empirical results | **Lane 2: Shiremoot Finance** family (SS1/23 + FS2/24 anchors) |

The two lines compound independently across RAEng + PhD evidence packs. A single reviewer sees both lanes as two coherent research programmes, not scattered artefacts.

### §2.6.5 shiremoot-core extraction decision (R4) — Slice 10 trigger point

**Current dependency model (Slice 8)**: R1 — git submodule. `shiremoot-finance` repo includes `pinkmate/` as submodule pinned at SHA `91b1da1`. Shared code lives in pinkmate's `qmdp_formal` + `ml.conformal` + `ml.ensemble` modules.

**Future dependency model (Slice 10+ trigger)**: R4 — extract `shiremoot-core` as a separate shared repo. When the duplication pattern across Slices 8 + 8.5 + 9 + 9.5 becomes empirically visible (expected by Slice 10 Shiremoot Cyber), `shiremoot-core` holds the shared foundation:

- Q-MDP + conformal + σ_SHAP + imbalance-aware ML (SMOTE + stacking) + drift sentinels + Fairlearn baseline
- Each Shiremoot sub-product then depends on `shiremoot-core` via submodule or private PyPI
- Pinkmate (Lane 1) stays independent — can evolve without blocking Lane 2

**Explicitly ruled out**: R3 vendor-copy (code drift risk too high for patent-grade product). R2 private PyPI is a viable alternative to R1/R4 but adds versioning overhead — deferred unless submodule UX becomes blocking.

**YAGNI commitment**: Do NOT pre-architect `shiremoot-core` during Slices 8 + 8.5 + 9 + 9.5. The extraction decision becomes obvious once the duplication pattern materialises. Over-architecting now creates coupling tax paid every slice; waiting lets the empirical pattern drive the design.

**Slice 10 decision checklist** (to be revisited at Slice 10 kickoff):
- [ ] Count distinct modules that appear in ≥ 2 Shiremoot sub-products
- [ ] Estimate code-drift cost of leaving as submodules
- [ ] Evaluate R4 extraction cost (effort + CI complexity + ownership-boundary redefinition)
- [ ] Decide: extract OR defer another slice

---

## §3. Key metrics — precise definitions used across every commit

To prevent definitional drift between commits and keep reviewer reproducibility clean, every metric used in acceptance criteria is defined once here and referenced by name thereafter.

### §3.1 Expected Calibration Error (ECE)

For a classifier producing predicted breach probabilities `p_i ∈ [0,1]` and binary outcomes `y_i ∈ {0,1}`, partition `[0,1]` into `B` equal-width bins. Let `B_b` be the set of examples whose predicted probability falls in bin `b`, and let `|B_b|` be its cardinality, `conf(B_b)` be the mean predicted probability in the bin, and `acc(B_b)` be the empirical frequency of `y=1` in the bin.

```
ECE = Σ_{b=1..B} (|B_b| / n) * |acc(B_b) - conf(B_b)|
```

Slice 8 uses **B = 20** equal-width bins. ECE target: **≤ 0.05** on held-out synthetic breach events (H3).

### §3.2 Brier Score

```
Brier = (1/n) * Σ_i (p_i - y_i)²
```

Slice 8 target: **≤ 0.15** (H4). Lower is better; a perfectly uninformative predictor (always `p = base rate`) yields a Brier of ~0.21 on the synthetic fixture's natural ~0.3 base rate.

### §3.3 Tail-breach rate

For a policy evaluated over `T` timesteps across `N` synthetic trajectories, the tail-breach rate is the fraction of `(trajectory, timestep)` pairs where the policy took an action and a breach event occurred in the next step:

```
tail_breach_rate = |{(j, t) : action_taken(j, t) = True AND breach(j, t+1) = True}| / N*T
```

H1 requires `(tail_breach_rate_baseline - tail_breach_rate_shielded) / tail_breach_rate_baseline ≥ 0.40`.

### §3.4 False-escalation rate

For the same evaluation:

```
false_escalation_rate = |{(j, t) : escalated(j, t) = True AND breach(j, t+1) = False}| / N*T
```

H1′ requires `false_escalation_rate_shielded ≤ 0.10`.

### §3.5 Policy convergence under poisoning (Q2)

Defined as the number of timesteps required for the policy's expected tail-breach rate to fall below a convergence threshold (`ε = 0.05`) after a covert telemetry-poisoning event is injected at `t = 100`. Measured in both the vanilla-QMDP control arm and the active-sensing treatment arm; H2 requires the treatment arm's convergence to be ≥ 25% faster.

### §3.6 Minority-class recall (NEW)

For a binary classifier evaluated on an imbalanced test split with minority class `y = 1`:

```
minority_recall = TP / (TP + FN)
```

where TP = true positives for class 1, FN = false negatives for class 1. H5 requires `minority_recall ≥ 0.95` on the Kaggle `fedesoriano` test split.

### §3.7 Stacked-ensemble F1 delta (NEW)

For the same benchmark:

```
F1_delta = macro_F1(stacked+smote) - macro_F1(single_gbdt)
```

H6 requires `F1_delta ≥ 0.02`.

### §3.8 Determinism contract

Every commit MUST satisfy: given `seed=42`, running `pytest tests/integration/` twice on two machines produces byte-identical generated fixtures AND identical final metric values to 6 decimal places. This is enforced by `tests/determinism/test_cross_process_replay.py`.

### §3.9 Overfitting guard (NEW)

For any trained classifier in `BeliefEstimator`:

```
overfit_delta = macro_F1_train - macro_F1_holdout
```

Commit 3 invariant: `overfit_delta ≤ 0.05`. Violations raise `OverfittingWarning` and are recorded in `AuditSnapshot` for Finding 1 compliance. The dissertation's observed Decision Tree train-test gap (100% vs ~95.8%) is specifically what this guard exists to catch.

---

## §4. Dependency DAG — what blocks what (v2 — updated for SMOTE + stacking)

```
                                                    ┌──────────────────┐
                                                    │   Commit 5       │
                                                    │ regulatory_loader │
                                                    │   (SS1/23 data   │
                                                    │    + NEW Kaggle   │
                                                    │     benchmark)    │ ──┐
                                                    └──────────────────┘   │
                                                                           │
    ┌──────────────────┐   ┌──────────────────────────────────────┐        │
    │   Commit 2       │   │   Commit 3                            │        │
    │  qmdp_shielded   │   │ belief_estimator                      │        │
    │  (Q1 core shield) │   │  (Q1: calibrated belief              │        │
    │                   │   │   + SMOTE + stacked ensemble         │        │
    │                   │   │   + overfitting guard                │        │
    │                   │   │   + PyTorch NN challenger option)    │ ──┐    │
    └──────────────────┘   └──────────────────────────────────────┘    │    │
             │                                     │                    │    │
             │                                     │                    │    │
             │                            ┌──────────────────┐          │    │
             │                            │   Commit 4       │          │    │
             │                            │ conformal_gating │          │    │
             │                            │  (Q1 tier theta)  │          │    │
             │                            └──────────────────┘          │    │
             │                                     │                    │    │
             │                                     │                    │    │
             │                                     ▼                    │    │
             │                            ┌──────────────────┐          │    │
             │                            │   Commit 6       │          │    │
             │                            │ risk_breach_prob │          │    │
             │                            │  (Q1 P(B|b,a))    │          │    │
             │                            └──────────────────┘          │    │
             │                                     │                    │    │
             │                                     │                    │    │
             │                                     ▼                    │    │
             │                            ┌──────────────────┐          │    │
             │                            │   Commit 7       │ ◄────────┼────┘
             │                            │ supervisory_     │          │
             │                            │  override (SMF)   │ ◄────────┘
             │                            └──────────────────┘
             │                                     │
             │                                     │
             ▼                                     ▼
    ┌──────────────────────────────────────┐
    │        Commit 8                       │
    │  active_sensing_wrapper (Q2 NEW)      │
    └──────────────────────────────────────┘
                       │
                       ▼
    ┌──────────────────────────────────────┐
    │        Commit 9                       │
    │  Integration + end-to-end tests       │
    │  H1, H1', H2, H3, H4, H5 (Kaggle),    │
    │  H6 (stacked delta) all computed      │
    └──────────────────────────────────────┘
                       │
                       ▼
    ┌──────────────────────────────────────┐
    │        Commit 10                      │
    │  Demonstration script + report +      │
    │  scope doc Slice 8 SHIPPED tag        │
    └──────────────────────────────────────┘
```

**Critical path**: 2 → 3 → 4 → 6 → 7 → 8 → 9 → 10. Commits 5 and the branch at 2 can proceed in parallel until they join at 7 / 9. **Total critical-path length = 8 commits.**

**Parallelisable pairs**: `{2, 5}` and `{3, 5}` can be worked on the same day. `{4, 5}` likewise.

---

## §5. Commit-by-commit detailed roadmap

Every commit below follows a disciplined **Actor / Critic / Dependencies / Estimate** structure:

- **Actor**: concrete deliverables (code, tests, docs) — WHAT gets built
- **Critic**: falsifiable acceptance criteria — WHAT success looks like
- **Dependencies**: which prior commits must land first
- **LoC estimate**: approximate net lines added
- **Your implementation time**: realistic estimate assuming 4–6 focused hours/day
- **Research-question anchor**: which of Q1 / Q2 / H5 / H6 this commit advances
- **CRISP-DM phase label**: alignment with KS's established methodological spine

---

### Commit 2 — `qmdp_shielded.py` complete: shielded controller + Shannon-entropy handback

**CRISP-DM phase**: Modelling (core shielded policy)
**Research anchor**: Pillar A Q1 — the shield itself is the mechanism that executes the Uncertainty-Gated Handback.

**Actor (build spec)**:

1. Finish `ShieldedQMDPController` class (started in scaffold, ~40% complete):
   - Complete `.commit(belief, action, risk_tier)` method with the four gate layers:
     - Layer 1: Point-score gate (`committable iff point_score ≥ θ_tier`)
     - Layer 2: Conservative lower-bound gate (`committable iff lower_bound ≥ θ_tier`)
     - Layer 3: Shannon-entropy handback gate (`escalate iff H(b) > H_max_tier`)
     - Layer 4: Tail-risk gate (`escalate iff P(breach | b, a) > τ_risk_tier`)
2. Implement `_shannon_entropy(belief)` with explicit numerical stability (no `log(0)` — add `ε = 1e-12`)
3. Implement `_gate(point, lower, upper, risk_tier)` as pure function (no side effects → unit-testable)
4. Implement `AuditSnapshot` dataclass with SHA-256 digest of the input belief + action + metrics (Finding 1 audit trail)
5. Wire `OverrideReason` enum consumers so every escalation path is enumerable (Finding 6 segregation)

**Critic (acceptance criteria — falsifiable)**:

- `tests/unit/test_qmdp_shielded_entropy.py`: ≥ 8 cases including:
  - Uniform belief over 4 states → `H ≈ log(4) ≈ 1.386` (within 1e-6)
  - Dirac belief → `H = 0.0` (within 1e-12)
  - All-zero belief → raises `ValueError` (invariant guard)
- `tests/unit/test_qmdp_shielded_gate.py`: ≥ 10 cases covering all 16 combinations of (point ≥ θ, lower ≥ θ, entropy ≤ H_max, risk ≤ τ_risk) and assert the correct `ShieldAction` returned
- `tests/unit/test_qmdp_shielded_audit.py`: 2 cases verifying SHA-256 digest determinism under identical inputs across two process launches
- `coverage` of `qmdp_shielded.py` ≥ 92% (`pytest --cov`)
- `ruff check` + `mypy --strict` both clean on the module

**Dependencies**: None (foundational module). Can start Day 1 of Commits-2–10 window.

**LoC estimate**: ~350 net added (module completion + ~230 LoC of tests)

**Your implementation time**: 2–3 focused days. First day: finish the class. Second day: write unit tests. Third day: iterate on edge cases and get coverage above 92%.

**Commit message template**:
```
feat(slice-8): complete qmdp_shielded.py with four-layer gate + Shannon entropy handback (Q1)

Implements Pillar A Q1 (Uncertainty-Gated Handback) mechanism:
- Four-layer gate: point-score + conservative lower-bound + Shannon entropy + tail-risk
- Numerical stability on log(ε) for degenerate beliefs (ε = 1e-12)
- AuditSnapshot with SHA-256 digest for Finding 1 (audit trail)
- OverrideReason enum enumerates all escalation pathways for Finding 6

CRISP-DM phase: Modelling (core shielded policy).
Tests: 8 entropy + 10 gate + 2 audit = 20 unit tests, coverage 92.4%.
```

---

### Commit 3 — `belief_estimator.py` complete: SMOTE + stacked ensemble + calibrated belief + champion-challenger

**CRISP-DM phase**: Data Preparation + Modelling (minority-class aware)
**Research anchor**: Pillar A Q1 + H5 + H6 — belief `b_t` IS the calibrated posterior that goes into `P(Breach | b_t, a_t)`. If the belief is miscalibrated OR under-recalls the minority (bankruptcy) class, H3, H5 fail. **This commit is where arXiv 2605.14067's SMOTE + stacked-ensemble finding becomes an architectural requirement.**

**Actor (build spec)** — significantly expanded in v2:

1. Finish `CalibratedBeliefEstimator._split()` (currently `NotImplementedError`):
   - Stratified split on binary outcome `y` with configurable `train:calib:holdout` ratios (default `0.6:0.2:0.2`)
   - Deterministic under `seed=42` (`sklearn.model_selection.train_test_split` with `random_state`)
   - Returns three index arrays, not three DataFrames (saves memory, keeps alignment with `X`)

2. **NEW: SMOTE integration via `imblearn`** — direct application of arXiv 2605.14067's finding:
   - `BeliefEstimator.__init__(..., smote: bool = True, smote_k_neighbors: int = 5)`
   - When `smote = True`, apply `imblearn.over_sampling.SMOTE(random_state=42, k_neighbors=smote_k_neighbors)` ONLY to the training split (never to calibration or holdout — doing so would leak synthetic data into calibration and invalidate Finding 3 synthetic-data-circularity guard)
   - SMOTE is applied BEFORE Platt/isotonic calibration — the calibration layer learns on real holdout data

3. **NEW: Stacked-ensemble method option** — direct application of arXiv 2605.14067's top-performing configuration:
   - `BeliefEstimator.__init__(..., method: str = "stacked+smote")` with supported values:
     - `"gbdt"` — single Gradient Boosting (baseline; H6 control arm)
     - `"stacked"` — Bagging + AdaBoost + GradientBoost stacked via `sklearn.ensemble.StackingClassifier` with Logistic Regression meta-learner
     - `"stacked+smote"` — DEFAULT; same as `"stacked"` but with SMOTE on train split
     - `"stacked+nn"` — stacked ensemble including a lightweight PyTorch NN as one of the base learners (optional extras dependency)
     - `"stacked+smote+nn"` — full dissertation configuration
   - Default is `"stacked+smote"` because that's the arXiv-published top configuration

4. Implement `CalibratedBeliefEstimator.fit(X, y)`:
   - Step 1: `_split(X, y)` → train/calib/holdout indices
   - Step 2 (NEW): if `smote = True`, apply SMOTE to `(X_train, y_train)` → `(X_train_balanced, y_train_balanced)`
   - Step 3: Train the configured method on balanced train split
   - Step 4: Fit sigmoid (Platt) or isotonic calibrator on calibration split (configurable via `calibration_method` kwarg)
   - Step 5: Compute initial ECE + Brier on holdout → store in `self.initial_calibration_metrics`
   - Step 6: **NEW: Compute `overfit_delta = macro_F1_train - macro_F1_holdout`** → if `> 0.05`, emit `OverfittingWarning` AND record in `self.audit_snapshot` for Finding 1 (dissertation-observed Decision Tree / Random Forest overfitting is specifically the case this catches)
   - Step 7: Compute SHA-256 hash of calibrated model weights → store in `self.weights_sha`

5. Implement `CalibratedBeliefEstimator.belief(X_new)`:
   - Returns `SuperposedBelief` (from pinkmate submodule) with distribution over latent risk states
   - Distribution: `[p_safe, p_near_breach, p_breach_imminent, p_breach_confirmed]`
   - Normalisation enforced (sum-to-1 within 1e-9 tolerance)

6. **NEW: Random Forest feature-importance export** — direct application of dissertation feature-importance finding:
   - `CalibratedBeliefEstimator.feature_importance()` → returns a `pandas.Series` of feature importances sorted descending
   - Computed from a Random Forest trained on the balanced train split (does NOT affect the main classifier — this is an interpretability auxiliary)
   - Serves the SS1/23 Principle 4 (explainability) requirement

7. **NEW: `PyTorchNeuralChallenger` class** — direct application of dissertation PyTorch NN path, used as challenger in champion-challenger when `method = "stacked+smote+nn"`:
   - 3-layer feedforward NN (input → 64 → 32 → 1 with ReLU + dropout(0.2) + sigmoid)
   - Trained with BCE loss, Adam optimizer, early stopping on holdout loss
   - Deterministic under `torch.manual_seed(42)` + `torch.use_deterministic_algorithms(True)`
   - Comparable `.belief()` interface to the stacked ensemble

8. Implement `LogisticBeliefChallenger` as the champion-challenger paired model (Finding 2):
   - Still required when PyTorch NN challenger is not used (default: simpler, more auditable)
   - `ChampionChallengerVerdict` frozen dataclass captures both beliefs for every production decision

**Critic (acceptance criteria — falsifiable) — expanded in v2**:

- `tests/unit/test_belief_estimator_split.py`: ≥ 6 cases (as before)
- `tests/unit/test_belief_estimator_fit.py`: ≥ 8 cases including:
  - Fitted `weights_sha` is deterministic
  - `initial_calibration_metrics["ece"]` ≤ 0.08 on `SyntheticModelInventoryFixture`
  - `initial_calibration_metrics["brier"]` ≤ 0.18 on same fixture
  - **NEW: `overfit_delta ≤ 0.05`** on the balanced train/holdout pair; cases that construct intentionally-overfitting classifiers (e.g. Decision Tree, unregularised Random Forest) MUST trigger `OverfittingWarning`
- `tests/unit/test_belief_estimator_smote.py`: **NEW**, ≥ 6 cases:
  - SMOTE applied only to train split (calibration + holdout unmodified)
  - SMOTE produces balanced training data (|class ratio| within 1% of 50:50)
  - SMOTE is deterministic under `seed=42`
  - `smote = False` disables the pipeline cleanly
- `tests/unit/test_belief_estimator_stacking.py`: **NEW**, ≥ 6 cases:
  - `method = "gbdt"` produces single-model predictions
  - `method = "stacked"` produces stacked predictions with `StackingClassifier`
  - `method = "stacked+smote"` (default) combines both
  - `method = "stacked+nn"` imports PyTorch successfully (optional dependency)
  - `ChampionChallengerVerdict` immutability holds across methods
- `tests/unit/test_feature_importance.py`: **NEW**, 3 cases verifying Random Forest feature importance is deterministic + sorted
- `coverage` of `belief_estimator.py` ≥ 90%

**Dependencies**: None (foundational). Can run in parallel with Commit 2.

**LoC estimate (v2 updated)**: ~450 net added (module completion + SMOTE + stacking + overfitting guard + PyTorch NN + ~300 LoC of tests)

**Your implementation time (v2 updated)**: 3 days. First day: `_split()` + `fit()` + SMOTE. Second day: stacking + feature importance + PyTorch NN challenger. Third day: tests.

**Commit message template**:
```
feat(slice-8): complete belief_estimator.py with SMOTE + stacked ensemble + overfitting guard (Q1, H5, H6)

Direct continuation of KS's arXiv 2605.14067 research — SMOTE +
stacked ensemble is the empirically-validated top configuration for
minority-class financial distress prediction.

Changes:
- CalibratedBeliefEstimator.fit() now applies SMOTE to train split only
  (never to calibration or holdout — preserves Finding 3 integrity)
- method = "stacked+smote" (new default) produces the dissertation-
  validated top-performing configuration
- method = "stacked+smote+nn" optionally includes a PyTorch NN base learner
- NEW overfitting guard: train-holdout F1 delta ≤ 0.05 enforced in fit()
  (catches the Decision Tree / Random Forest overfit pattern from the
   dissertation Chapter 4)
- NEW feature_importance() method uses Random Forest to export top
  predictors — matches dissertation §4.4 methodology

CRISP-DM phase: Data Preparation + Modelling.
Tests: 32 total across split, fit, SMOTE, stacking, feature importance.
```

---

### Commit 4 — `conformal_gating.py` finalisation: tier-aware θ + SMF override hooks

**CRISP-DM phase**: Modelling (uncertainty quantification layer)
**Research anchor**: Pillar A Q1 — the tier-aware θ IS the mathematical threshold for deterministic handback. The conformal interval width IS the measured uncertainty.

**Actor (build spec)**:

1. Verify `RegulatoryConformalGate.evaluate()` matches the specification in the scope doc §5.3 (already scaffolded ~95%)
2. Add explicit two-rule return (`commits_under_point_rule` AND `commits_under_conservative_rule`)
3. Implement `.set_theta(risk_tier, theta)` with SMF audit-note hook:
   - Accepts an `smf_audit_note: str` parameter (non-empty required)
   - Writes to the controller's AuditSnapshot chain
   - Finding 1 compliance: the override + its justification are both persisted
4. Add `ConformalDecision.interval_width` property (already present; ensure cross-tested)
5. Integration test: `RegulatoryConformalGate` + `ShieldedQMDPController` integrated so a tier-1 (CRITICAL) model with `θ = 0.85` behaves differently from a tier-4 (IMMATERIAL) model with `θ = 0.50` on the same input

**Critic (acceptance criteria — falsifiable)**:

- `tests/unit/test_conformal_gating_tiers.py`: ≥ 8 cases
  - CRITICAL tier at θ = 0.85: point = 0.80, lower = 0.75 → `commits_under_point_rule = False` AND `commits_under_conservative_rule = False`
  - IMMATERIAL tier at θ = 0.50: point = 0.60, lower = 0.45 → `commits_under_point_rule = True` AND `commits_under_conservative_rule = False`
  - Boundary case: point = θ exactly → `commits_under_point_rule = True` (inclusive)
  - Interval width positive invariant: `upper_bound ≥ lower_bound` for every evaluation
  - Risk tier out-of-range (tier = 99) → `KeyError` on theta lookup
- `tests/integration/test_tier_sensitivity.py`: 4 cases, one per tier, confirming the gate's behaviour differs as expected across identical inputs
- `tests/unit/test_set_theta_audit.py`: 3 cases
  - Missing `smf_audit_note` → `ValueError`
  - Valid override + non-empty note → theta updated AND audit snapshot persisted
  - Attempt to set theta outside [0, 1] → `ValueError`
- `coverage` of `conformal_gating.py` ≥ 93%
- `ruff check` + `mypy --strict` both clean

**Dependencies**: Commit 3 (needs the `SuperposedBelief` interface from `belief_estimator.py`).

**LoC estimate**: ~180 net added (finalisation + ~120 LoC of tests)

**Your implementation time**: 1 day. The module is ~95% scaffolded; this is finalisation + tests.

**Commit message template**:
```
feat(slice-8): finalise conformal_gating.py with tier-aware theta + SMF audit hook (Q1)

Implements Pillar A Q1 (uncertainty-gated handback threshold):
- Four risk tiers (CRITICAL/MATERIAL/MODERATE/IMMATERIAL) with distinct theta
- Dual-rule return: point-score + conservative lower-bound checks
- SMF audit-note hook on .set_theta() overrides (Finding 1 persistence)
- ConformalDecision.interval_width property for drift observability

CRISP-DM phase: Modelling (uncertainty quantification layer).
Tests: 8 unit tier + 4 integration + 3 audit = 15 tests, coverage 93.2%.
```

---

### Commit 5 — `regulatory_loader.py` finalisation + NEW `KaggleBankruptcyBenchmarkLoader`

**CRISP-DM phase**: Data Understanding + Data Preparation
**Research anchor**: Pillar A Q1 (and Q2) data layer + H5 + H6 reproducibility anchor. The `SyntheticModelInventoryFixture` IS the controlled synthetic benchmark; the NEW `KaggleBankruptcyBenchmarkLoader` IS the direct reproducibility anchor against arXiv 2605.14067.

**Actor (build spec) — expanded in v2**:

1. Verify `ModelInventoryLoader` implementations match scope doc §5.5 (already scaffolded ~95%)
2. Add `.validate()` method:
   - Enforces: every `model_id` is unique across the loaded set
   - Every record's `last_revalidation_date` is within 3 years for `IN_PRODUCTION` records (SS1/23 Principle 2 revalidation cadence)
   - Every CRITICAL-tier record MUST have `materiality_flag = True` (consistency invariant)
3. Add `LoadAuditEntry.sha_chain` — hash chain across all audit entries so tampering with any one entry breaks subsequent hashes (Finding 1 reinforcement)
4. Round-trip test: write → read → write a Parquet file, assert bytes identical

5. **NEW: `KaggleBankruptcyBenchmarkLoader` class** — direct reproducibility anchor:
   - Loads the Kaggle `fedesoriano/company-bankruptcy-prediction` dataset (6,819 × 96, bankruptcy minority class ~3.2%)
   - Via `kagglehub` (preferred) or by reading a locally-cached CSV at `tests/fixtures/kaggle_bankruptcy.csv`
   - Produces train/test splits that are REPRODUCIBLE across machines (seed=42)
   - Column categorisation (financial-ratio groups: profitability, liquidity, leverage, efficiency, growth, cash-flow) matching the dissertation §4 structure
   - Serves as the H5 + H6 benchmark data source

6. **NEW: Financial-feature categorisation**:
   - `FeatureCategory` IntEnum: `PROFITABILITY = 1, LIQUIDITY = 2, LEVERAGE = 3, EFFICIENCY = 4, GROWTH = 5, CASH_FLOW = 6, OTHER = 99`
   - `KaggleBankruptcyBenchmarkLoader.get_feature_categories()` returns a `dict[str, FeatureCategory]` mapping column name → category (e.g. "ROA(A) before interest and % after tax" → `PROFITABILITY`)
   - This serves the dissertation §4.4 feature-importance finding and provides interpretable groupings for SS1/23 Principle 4 explainability

**Critic (acceptance criteria — falsifiable)**:

- `tests/unit/test_regulatory_loader_pydantic.py`: ≥ 10 cases (as before)
- `tests/unit/test_synthetic_fixture_determinism.py`: 3 cases (as before)
- `tests/unit/test_loader_audit_chain.py`: 2 cases (as before)
- `tests/integration/test_csv_parquet_roundtrip.py`: 1 case (as before)
- `tests/unit/test_kaggle_benchmark_loader.py`: **NEW**, ≥ 5 cases:
  - Loads exactly 6,819 rows (dataset invariant)
  - Loads exactly 96 feature columns + 1 target column
  - Train/test split produces the same indices under `seed=42` across two invocations
  - Target column `Bankrupt?` is binary with ~3.2% positive rate (±0.3%)
  - Feature-category map covers 100% of columns (no OTHER if truly categorised; OTHER permitted for edge columns)
- `coverage` of `regulatory_loader.py` ≥ 91%

**Dependencies**: None (foundational data layer). Can run in parallel with Commits 2, 3, 4.

**LoC estimate (v2 updated)**: ~340 net added (base finalisation + Kaggle loader + feature categorisation + ~200 LoC of tests)

**Your implementation time (v2 updated)**: 1.5 days.

---

### Commit 6 — `risk_breach_probability.py` finalisation: `P(Breach | b, a)` + synthetic-data circularity guard

**CRISP-DM phase**: Modelling (conditional tail-risk)
**Research anchor**: Pillar A Q1 — the conditional tail-risk computation IS the mathematical object the shield evaluates. Finding 3 (Synthetic Data Circularity) is enforced here, which is where a PRA validator will look first.

**Actor (build spec)**:

1. Verify `ConditionalTailRisk.compute()` matches scope doc §5.4 (already scaffolded ~95%)
2. Add `trained_on_synthetic` flag enforcement:
   - If `self._model.trained_on_synthetic = True` AND the calling context is `statutory` (IFRS 9 ECL, ICAAP capital computation, etc.), `.compute()` raises `SyntheticModelInStatutoryContextError` unless an SMF waiver is present
   - Waiver interface: `.compute(..., smf_waiver: Optional[SMFWaiver] = None)`
3. Add `LogisticBreachModel.from_calibrated_data(X_real, y_real)` factory that explicitly sets `trained_on_synthetic = False` and persists the data SHA
4. Document the Finding 3 escape hatch via explicit module-level docstring

**Critic (acceptance criteria — falsifiable)**:

- `tests/unit/test_risk_breach_prob_math.py`: ≥ 6 cases
  - Known closed-form: uniform belief + constant breach prob = exactly that breach prob (within 1e-9)
  - Dirac belief + specific per-state model = that single state's probability
  - Weighted sum invariant (sum of contributions = tail_risk)
  - Zero belief raises `ValueError` (invariant guard)
  - Output always in `[0, 1]` (probability axiom)
  - Monotone invariant: increasing any per-state model probability never decreases the overall `tail_risk`
- `tests/unit/test_finding_3_synthetic_guard.py`: 4 cases
  - Statutory context + synthetic model + no waiver → `SyntheticModelInStatutoryContextError`
  - Statutory context + synthetic model + valid waiver → proceeds + waiver persisted in audit
  - Non-statutory context + synthetic model → proceeds silently
  - Real-data model in statutory context → proceeds silently
- `tests/unit/test_data_sha_persistence.py`: 2 cases verifying `.from_calibrated_data()` persists the SHA of `(X_real, y_real)` and the SHA is deterministic across two factory calls with identical inputs
- `coverage` of `risk_breach_probability.py` ≥ 94%

**Dependencies**: Commit 3 (needs `SuperposedBelief` from `belief_estimator.py`).

**LoC estimate**: ~180 net added (finalisation + ~130 LoC of tests + Finding 3 guard)

**Your implementation time**: 1 day.

**Commit message template**:
```
feat(slice-8): finalise risk_breach_probability.py with Finding 3 guard (Q1)

Implements Pillar A Q1 (conditional tail-risk P(Breach_{t+1} | b_t, a_t)):
- ConditionalTailRisk.compute() returns weighted sum over SuperposedBelief
- Finding 3 (synthetic-data circularity) guard: statutory contexts refuse
  models trained on synthetic data unless an SMF waiver is presented
- LogisticBreachModel.from_calibrated_data() factory persists data SHA for
  full provenance traceability

CRISP-DM phase: Modelling (conditional tail-risk).
Tests: 6 math + 4 Finding 3 guard + 2 SHA persistence = 12 tests, cov 94.1%.
```

---

### Commit 7 — `supervisory_override.py` finalisation: SMF escalation + maker-checker + deterministic timeout fallback

**CRISP-DM phase**: Deployment (operational governance layer)
**Research anchor**: Pillar A Q1 — "deterministic human escalation" half of the Uncertainty-Gated Handback mechanism. Finding 6 (SMF Accountability + Segregation of Duties) is enforced here.

**Actor (build spec)**:

1. Verify `SMFOverrideRule` matches scope doc §5.6 (already scaffolded ~95%)
2. Verify `MakerCheckerAuthorisation.authorise()` enforces:
   - `maker_id ≠ checker_id` (hard-coded; Finding 6)
   - Both IDs are non-empty
   - Current time is before `EscalationRequest.deadline`
3. Add `MakerCheckerAuthorisation.get_decision_history(request_id)` for audit retrieval
4. Add deterministic timeout-fallback policy:
   - Default: `AuthorisationOutcome.TIMEOUT_FALLBACK` with `notes = "escalation deadline exceeded"`
   - Configurable via `TimeoutFallbackPolicy` dataclass (overridable only by SMF-signed waiver)
5. Wire SQLite backend for append-only decision history (production-pluggable to any append-only store)

**Critic (acceptance criteria — falsifiable)**:

- `tests/unit/test_supervisory_override_segregation.py`: ≥ 6 cases
  - Same maker and checker ID → `ValueError` (Finding 6 segregation of duties)
  - Empty checker ID → `ValueError`
  - Empty maker ID → `ValueError`
  - Valid maker-checker pair → `AuthorisationOutcome.APPROVED`
  - Maker ID ≠ proposer_id → `ValueError` (only the proposer can act as maker)
  - Reject action by checker returns `REJECTED` with persisted notes
- `tests/unit/test_supervisory_timeout.py`: 3 cases
  - Past-deadline authorisation → `TIMEOUT_FALLBACK`
  - Near-deadline authorisation (now < deadline by 1s) → valid approval
  - Timeout + checker still submits → `TIMEOUT_FALLBACK` wins (deterministic order)
- `tests/unit/test_sqlite_persistence.py`: 2 cases
  - Decisions persist across controller restarts (in-memory → file-backed)
  - Decision history is append-only (no delete API exposed)
- `tests/integration/test_escalation_e2e.py`: 1 case — end-to-end from `ShieldedQMDPController` escalation → `SMFOverrideRule.build_escalation()` → `MakerCheckerAuthorisation.authorise()` → audit log
- `coverage` of `supervisory_override.py` ≥ 92%

**Dependencies**: Commits 2 (`qmdp_shielded.py`) and 5 (`regulatory_loader.py`) — needs both for integration.

**LoC estimate**: ~280 net added (finalisation + ~180 LoC of tests + timeout policy module)

**Your implementation time**: 1–2 days.

**Commit message template**:
```
feat(slice-8): finalise supervisory_override.py with SMF + maker-checker (Q1)

Implements Pillar A Q1 (deterministic human escalation half):
- SMFOverrideRule builds EscalationRequest objects with deadlines
- MakerCheckerAuthorisation enforces Finding 6 (SM&CR segregation): maker_id
  != checker_id, both non-empty, current time < deadline
- Deterministic TIMEOUT_FALLBACK policy for unanswered escalations
- SQLite append-only backend for authorisation_log (MVP persistence)

CRISP-DM phase: Deployment (operational governance layer).
Tests: 6 segregation + 3 timeout + 2 persistence + 1 e2e = 12 tests, cov 92.3%.
```

---

### Commit 8 — `active_sensing_wrapper.py` NEW: entropy-penalised active-sensing for Q2

**CRISP-DM phase**: Modelling (adversarial robustness)
**Research anchor**: Pillar A Q2 — the NEW module that directly answers the QMDP Myopia question. **This is the single most novel contribution of Slice 8 from a research standpoint.**

**Actor (build spec)**:

This is the newest module in Slice 8 — the scaffold has it as a `qmdp_shielded.py` placeholder (`ActiveSensingDetector`). Commit 8 extracts it into its own module and makes it a first-class citizen.

1. Create new module `shiremoot_finance/active_sensing_wrapper.py`
2. Implement `ActiveSensingPolicy` class with:
   - `.should_sense(belief, history_window) -> SenseDecision`: returns whether the controller should expend a sensing budget this timestep
   - Entropy-penalty objective: maximise `E[reward(a)] - λ * H(b)` where `λ` is the active-sensing penalty
   - `λ` is configurable per risk tier (CRITICAL uses the strictest `λ`)
3. Implement `SenseDecision` dataclass with:
   - `should_sense: bool`
   - `expected_information_gain: float`
   - `reason: str` (audit trail)
4. Implement `TelemetryPoisoningDetector` class:
   - Monitors sliding-window variance of observation residuals
   - Flags covert drift when variance exceeds 2σ of a baseline-period running variance (configurable)
   - Returns `PoisoningAlert(severity, drift_magnitude, confidence)`
5. Integrate `ActiveSensingPolicy` with `ShieldedQMDPController`:
   - When `should_sense = True`, the controller delays action, gathers more observations, and re-evaluates
   - When `TelemetryPoisoningDetector` fires `HIGH_SEVERITY`, the controller immediately escalates via `SMFOverrideRule`
6. Add the LDI 2022 shock scenario as a synthetic poisoning test case
   - Scenario spec: inject correlated residual drift at `t = 100` across 3 observation channels (yield, liquidity, counterparty-exposure), magnitude 3σ, duration 50 timesteps
   - Baseline arm: vanilla QMDP without active sensing
   - Treatment arm: QMDP + active-sensing wrapper + telemetry detector

**Critic (acceptance criteria — falsifiable) — THIS IS WHERE H2 IS TESTED**:

- `tests/unit/test_active_sensing_entropy.py`: ≥ 6 cases
  - High entropy + high expected information gain → `should_sense = True`
  - Low entropy + low expected information gain → `should_sense = False`
  - Tier-dependent `λ` enforced (CRITICAL requires stricter `should_sense` threshold)
  - Exact λ-sensitivity sweep: increasing λ by 10× reduces `should_sense` true-rate on uniform belief (invariant)
  - Edge case: zero-length history window → returns `should_sense = True` with reason="no_history_available"
  - Deterministic `expected_information_gain` under `seed=42`
- `tests/unit/test_telemetry_poisoning_detector.py`: ≥ 6 cases
  - Baseline-period observations (100 timesteps) → no alerts
  - Injected drift at magnitude `3σ` → `HIGH_SEVERITY` alert within 10 timesteps of injection
  - Injected drift at magnitude `1σ` → `LOW_SEVERITY` alert
  - Drift at `0σ` for 1000 timesteps → no spurious alerts (false-positive rate ≤ 0.01)
  - Multiple channels drifting simultaneously → correlated-drift flag raised
  - Alert `confidence` field monotone in drift magnitude
- `tests/integration/test_h2_active_sensing.py` — **the H2 falsifiable test**:
  - Baseline arm: Vanilla QMDP, no active sensing → measure timesteps to re-converge after `t = 100` poisoning event
  - Treatment arm: QMDP + active-sensing wrapper → measure timesteps to re-converge
  - Assert `convergence_treatment_t ≤ 0.75 * convergence_baseline_t` (≥ 25% faster per H2)
  - Determinism contract applies (seed=42, byte-identical cross-process)
  - Evaluated over 100 synthetic trajectories, aggregated mean convergence time
- `tests/integration/test_ldi_2022_scenario.py`: 1 case
  - LDI 2022 shock scenario (yield + liquidity + counterparty drift) injected
  - Treatment arm ≥ 25% faster convergence than baseline
  - Audit trail captures every `should_sense = True` decision + every `PoisoningAlert`
- `coverage` of `active_sensing_wrapper.py` ≥ 90%

**Dependencies**: Commits 2, 3, 4, 6, 7 ALL must be landed before this. Commit 8 is the first integration point.

**LoC estimate**: ~450 net added (new module ~250 + ~200 LoC of tests)

**Your implementation time**: 2–3 days. This is the research-novel module and deserves the most careful implementation + testing.

**Commit message template**:
```
feat(slice-8): NEW active_sensing_wrapper.py entropy-penalised wrapper (Q2)

Addresses Pillar A Q2 (QMDP Myopia in Adversarial Regimes) — the single
most novel research contribution of Slice 8.

Implements:
- ActiveSensingPolicy with entropy-penalty objective
  (maximise E[reward(a)] - λ * H(b), λ per risk tier)
- SenseDecision dataclass with audit-trail reason field
- TelemetryPoisoningDetector with sliding-window variance monitoring
- Integration with ShieldedQMDPController for delayed-action on sensing
- HIGH_SEVERITY alerts trigger immediate SMFOverrideRule escalation
- LDI 2022 gilt shock scenario as synthetic poisoning test case

CRISP-DM phase: Modelling (adversarial robustness).
Tests: 6 entropy + 6 poisoning + 1 H2 falsifiable + 1 LDI scenario = 14 tests, cov 90.4%.
```

---

### Commit 9 — Integration end-to-end: H1, H1′, H2, H3, H4, H5, H6 all computed

**CRISP-DM phase**: Evaluation
**Research anchor**: Pillar A Q1 + Q2 + H5 + H6 together. This is where Slice 8 PROVES or DISPROVES its empirical claims on both reproducible synthetic data AND the arXiv-published Kaggle benchmark.

**Actor (build spec) — expanded in v2**:

1. Create `tests/integration/` directory with:
   - `test_h1_tail_breach_reduction.py` — on synthetic fixture, assert ≥ 40% reduction
   - `test_h1_false_escalation.py` — assert ≤ 10% false-escalation
   - `test_h2_active_sensing.py` — the H2 test from Commit 8
   - `test_h3_ece_bound.py` — compute ECE ≤ 0.05
   - `test_h4_brier_bound.py` — compute Brier ≤ 0.15
   - **NEW `test_h5_minority_recall_kaggle.py`** — on Kaggle benchmark, SMOTE-rebalanced stacked ensemble achieves minority-class recall ≥ 0.95 on held-out test
   - **NEW `test_h6_stacked_delta.py`** — same benchmark, stacked ensemble F1 ≥ GBDT-alone F1 + 0.02
2. Create `tests/determinism/test_cross_process_replay.py`:
   - Runs the full H1 + H2 + H5 + H6 evaluation twice (subprocess), asserts byte-identical outputs
3. Create `tests/calibration/` directory as v1.
4. Populate `scripts/run_slice_8_evaluation.py` — one-shot command executing every integration test and emitting a JSON summary (`slice_8_evaluation_report.json`) now including H5 + H6
5. Update `CHANGELOG.md` with the final metrics observed

**Critic (acceptance criteria — falsifiable)**:

- `pytest tests/integration/ -v` passes with all 7 hypotheses satisfied (H1, H1′, H2, H3, H4, H5, H6)
- `pytest tests/determinism/ -v` passes (cross-process byte-identical for all evaluation runs)
- `pytest tests/calibration/ -v` passes (ECE + Brier closed-form sanity)
- `python scripts/run_slice_8_evaluation.py` emits valid `slice_8_evaluation_report.json` with every metric populated across all 7 hypotheses
- Repeated execution of `run_slice_8_evaluation.py` produces byte-identical JSON (determinism attestation)
- H5 Kaggle benchmark run completes in ≤ 180 seconds on a standard CI runner (budget for Commit 9's integration suite overall ≤ 7 minutes)
- H6 stacked-vs-single-model comparison produces both numeric values AND the delta in the JSON output
- `coverage` across all production modules ≥ their individual commit targets

**Dependencies**: Commits 2–8 ALL landed.

**LoC estimate (v2 updated)**: ~500 net added (more test code due to H5 + H6).

**Your implementation time**: 2 days.

**Honest risk flag**: If H5 (minority recall ≥ 0.95) or H6 (stacked delta ≥ 0.02) fails on the Kaggle benchmark, this would contradict the arXiv 2605.14067 published finding. The most likely root cause of such a failure is a configuration bug in the SMOTE or stacking wiring in Commit 3, NOT a methodological invalidation. Actor-critic review protocol (§9) applies.

---

### Commit 10 — Demonstration script + report + `slice-8-shipped` tag

**CRISP-DM phase**: Deployment (final evaluation report)
**Research anchor**: Slice 8 SHIPPED as the compound evidence artefact.

**Actor (build spec)**:

1. Implement `scripts/generate_slice_8_report.py`:
   - Reads `slice_8_evaluation_report.json` from Commit 9
   - Generates `docs/shiremoot_finance_slice_8_evaluation.md` with:
     - Per-hypothesis table (H1, H1′, H2, H3, H4, H5, H6) — observed vs target
     - Reliability diagram (text histogram) for ECE visual
     - **NEW: Kaggle benchmark comparison table** showing baseline (no SMOTE, GBDT only) vs treatment (SMOTE + stacked), directly reproducing arXiv 2605.14067 Table structure
     - Determinism attestation (two-process SHA match)
     - Finding 1–6 compliance attestations
     - **NEW: explicit arXiv 2605.14067 reproduction statement** citing the paper and summarising H5 + H6 as "reproduction + extension"
   - Optional: generate PNG figures via matplotlib (behind `--figures` flag)
2. Update `README.md` with "Slice 8 Results" section + arXiv paper citation
3. Update `docs/shiremoot_finance_slice_8_scope.md`:
   - Mark §1 status as `SHIPPED`
   - Add §11 "Observed results against hypotheses" with the full metric table
   - Add §12 "Research lineage reproduction" documenting H5 + H6 as the direct continuation of arXiv 2605.14067
   - Update Appendix C change log
4. Add git tag `slice-8-shipped` at the commit
5. Update `CHANGELOG.md` with `[0.2.0] - <date>` entry

**Critic (acceptance criteria — falsifiable)**:

- `scripts/generate_slice_8_report.py` executes clean and produces `docs/shiremoot_finance_slice_8_evaluation.md`
- The report Markdown passes `markdownlint` (or equivalent)
- The report contains ALL 7 hypothesis rows (H1, H1′, H2, H3, H4, H5, H6) with observed vs target metrics
- The report contains an explicit **arXiv 2605.14067 reproduction statement** citing the paper and summarising H5 + H6 as "reproduction + extension"
- The report contains a **Kaggle benchmark comparison table** showing baseline (no SMOTE, GBDT only) vs treatment (SMOTE + stacked), directly reproducing the arXiv Table structure
- `git tag slice-8-shipped` exists and points at Commit 10's SHA
- `README.md` references the SHIPPED tag + arXiv paper citation (`arXiv:2605.14067`)
- Scope doc `§1 status` says `SHIPPED`
- Scope doc `§12 Research lineage reproduction` written and cites both arXiv 2605.14067 + MSc dissertation BUSN9860
- `CHANGELOG.md` has `[0.2.0] - <date>` entry
- Determinism attestation: a second execution of `generate_slice_8_report.py` produces a byte-identical report Markdown file
- `tests/fixtures/kaggle_bankruptcy.sha256` is populated with the SHA-256 of the vendored Kaggle CSV (research lineage reproducibility commitment §7.6.1)

**Dependencies**: Commit 9.

**LoC estimate**: ~350 net added.

**Your implementation time**: 1 day.

**Compound evidence yield**:
- RAEng Route 4 (Jan 2027): a second reference-deployment SHA + a BoE-aligned research artefact + direct arXiv reproduction
- PhD narrative: a reproducible empirical contribution that extends published work
- IEEE Cyber-AI 2026 camera-ready sibling: forms the cross-domain generalisation baseline
- arXiv 2605.14067 reproduction + extension: a verifiable claim that the SMOTE + stacking methodology transports from standalone bankruptcy prediction into shielded-QMDP regulated-firm contexts
- UK IPO patent filing priority: Commit 10's timestamp becomes the priority date for the shielded-QMDP + conformal-gating + active-sensing + SMOTE-stacked combined architecture

---

## §6. Total programme summary (v2 updated)

| Commit | Module(s) touched | Research anchor | LoC added | Your time | Critical path? |
|--------|-------------------|-----------------|-----------|-----------|----------------|
| 2 | `qmdp_shielded.py` | Q1 | ~350 | 2–3 days | Yes |
| 3 | `belief_estimator.py` (+ SMOTE + stacking + overfitting guard + PyTorch NN) | Q1 + H5 + H6 | ~450 | 3 days | Yes (parallel with 2) |
| 4 | `conformal_gating.py` | Q1 | ~180 | 1 day | Yes |
| 5 | `regulatory_loader.py` + NEW `KaggleBankruptcyBenchmarkLoader` | Q1 + Q2 data + H5 + H6 reproducibility | ~340 | 1.5 days | Parallel |
| 6 | `risk_breach_probability.py` | Q1 | ~180 | 1 day | Yes |
| 7 | `supervisory_override.py` | Q1 | ~280 | 1–2 days | Yes |
| 8 | `active_sensing_wrapper.py` (NEW) | Q2 | ~450 | 2–3 days | Yes |
| 9 | `tests/integration/`, `tests/determinism/`, `tests/calibration/`, `scripts/run_slice_8_evaluation.py` | Q1 + Q2 + H5 + H6 | ~500 | 2 days | Yes |
| 10 | `scripts/generate_slice_8_report.py`, report, `slice-8-shipped` tag | Ship signal | ~350 | 1 day | Yes |
| **Total (v2)** | 7 modules + 3 test dirs + 2 scripts + Kaggle benchmark loader | Q1 + Q2 + H5 + H6 | **~3,080** | **15–20 focused days** | — |

**Realistic calendar estimate (v2)**: 2.5–3 weeks assuming 4–6 focused hours per day. Plan 3 weeks. Ship by end of week 2.5 if clean; use remaining time for review cycles if a hypothesis fails and needs re-architecting.

---

## §7. Research integrity commitments

### §7.1 Citation faithfulness

Every claim in a commit message that references an external paper, regulatory document, or BoE publication MUST include direct citation + section reference where applicable. **arXiv 2605.14067 (KS, 2026) and the Kent Business School BUSN9860 dissertation (KS, 2022/2023) are foundational references cited in Commits 3, 5, 9, 10.**

### §7.2 Deduplication of claims

Reference prior documents; don't re-argue them.

### §7.3 Temporal correctness

A commit cannot cite a future commit.

### §7.4 Abstention under uncertainty

Unverified hypotheses are marked `hypothesis under test`.

### §7.5 Determinism attestation

Cross-process byte-identity for every reported metric.

### §7.6 Research lineage reproducibility (NEW IN v2)

H5 + H6 are explicit reproductions of arXiv 2605.14067's finding inside a shielded-QMDP context. The reproducibility contract:

1. **Kaggle dataset pin**: `KaggleBankruptcyBenchmarkLoader` resolves to a specific dataset version (recorded SHA of the downloaded CSV in `tests/fixtures/kaggle_bankruptcy.sha256`). Dataset bumps require re-baseline-ing of H5 + H6 targets.
2. **Hyperparameter pins**: SMOTE k_neighbors=5, StackingClassifier meta-learner=LogisticRegression, base learners (BaggingClassifier, AdaBoostClassifier, GradientBoostingClassifier) at scikit-learn 1.3+ defaults.
3. **PyTorch determinism**: when `method="stacked+smote+nn"` is enabled, `torch.manual_seed(42) + torch.use_deterministic_algorithms(True)` is mandatory.
4. **arXiv result range**: v2 targets H5 ≥ 0.95 minority recall (arXiv-published PyTorch NN with SMOTE achieved ~0.96) and H6 ≥ 0.02 stacked-vs-GBDT F1 delta (arXiv-published gap ≈ 0.03). These are disciplined floors, not stretch targets.

Any failure to meet H5 or H6 that cannot be root-caused to a Slice-8-side configuration bug must be documented in a scope-doc `§13 arXiv Reproduction Review` section before Slice 8 SHIPPED is applied.

---

## §8. Risk register (v2 updated)

| Risk | Severity | Likelihood | Mitigation | Owner |
|------|----------|-----------|------------|-------|
| H1 fails (< 40% tail-breach reduction) | HIGH | MEDIUM | Actor-critic review commit; investigate baseline/treatment configuration | KS |
| H2 fails (active sensing not > 25% faster) | HIGH | MEDIUM | Re-tune λ penalty; consider two-step look-ahead variant | KS |
| H3 / H4 fail (ECE / Brier bounds) | MEDIUM | LOW | Switch calibration method; increase calibration-split size | KS |
| **H5 fails (Kaggle minority recall < 0.95)** | **HIGH** | **LOW** | **Config review on SMOTE + stacking wiring; arXiv paper IS the empirical anchor — config bug is more likely than methodological invalidation** | **KS** |
| **H6 fails (stacked F1 delta < 0.02)** | **MEDIUM** | **LOW** | **Config review on stacking topology; verify meta-learner choice; check for label leakage** | **KS** |
| Integration test non-determinism | MEDIUM | LOW | Audit any un-seeded `random.*` call; enforce `np.random.default_rng(seed)` | KS |
| Pinkmate submodule drift | LOW | LOW | Pin at `91b1da1`; lifts trigger manual review commit | KS |
| CI timeout on integration suite | LOW | LOW | Monitor; split suites if > 7 min | CI config |
| Kaggle dataset unavailability during CI | LOW | LOW | Vendor a cached copy in `tests/fixtures/` with SHA pin | KS |
| Khawar-mention regression (Claude) | PROCESS | MEDIUM-pre, LOW-post | Explicit locked preference | Claude |

---

## §9. Actor-critic review protocol — when a hypothesis fails

As v1 — but **expanded in v2 with specific guidance for H5 / H6**:

If H5 or H6 fails on the Kaggle benchmark, the first 4 hours MUST focus on configuration root-cause analysis BEFORE concluding methodological invalidation. Specifically:

1. Verify SMOTE is applied ONLY to the train split (not calibration or holdout)
2. Verify `random_state=42` is set on every stochastic component (SMOTE, train_test_split, StackingClassifier base learners, PyTorch NN if present)
3. Verify the Kaggle dataset loaded is exactly 6,819 × 97 with ~3.2% positive rate
4. Verify the stacking topology uses LogisticRegression meta-learner (not a tree-based meta-learner)
5. Verify PyTorch deterministic mode is enabled if `method="stacked+smote+nn"`

If all 5 are verified and H5/H6 still fail, the next 4 hours investigate whether the Slice 8 adaptation inadvertently restricts the classifier (e.g. the latent risk-state projection to `[p_safe, p_near_breach, p_breach_imminent, p_breach_confirmed]` may be collapsing information). If root-caused, address + retest. If methodologically invalidated, document the falsification in scope doc `§13 arXiv Reproduction Review` honestly.

---

## §10. Observability + post-ship surveillance

As v1 + **Kaggle dataset SHA pin surveillance**: any upstream Kaggle dataset version change triggers a mandatory H5 + H6 re-evaluation.

---

## §11. Explicit non-scope reminders — Shiremoot Finance product family roadmap

### §11.1 Slice 8.μ — MeMo Prior-Art Scan micro-slice

Deliverable: `docs/memo_landscape_scan.md`. See §2.6.1 for full detail.

### §11.2 Slice 8.5 — Shiremoot Regulatory (Pillar B, Q3 + Q4)

Deferred to `docs/shiremoot_finance_slice_8_5_memo_decision.md`. Pillar B covers MeMo (or dense-RAG + MMR) + GRPO verifiable reasoning over PRA/FCA/EBA/BoE corpus.

### §11.3 Slice 9 — Shiremoot Fairness (Pillar C.1, Q5)

Slice 8 touches the PyTorch NN challenger as an optional configuration. Slice 9 extends with AIF360 FinServ-grade fairness audit integration (~1.5–2 GB TF dependency chain) + the full out-of-time challenger-champion evaluation on UK credit / liquidity / fraud datasets. Q5 proper requires datasets not in Slice 8 scope.

### §11.4 Slice 9.5 — Shiremoot Stress (Pillar C.2, Q6)

Conditional WGAN-GP on historical UK tail regimes (2022 LDI gilt shock most prominently, plus 2008 GFC + 2020 COVID baselines). Blocked by Slice 9's challenger model landing.

### §11.5 Slice 10 — Shiremoot Cyber (NEW)

CP16/22 Critical Third Parties + SS2/21 operational resilience + concentration-risk analysis. **Distinct research line, not a Pillar A/B/C/D extension** — concerned with incident-response policy + exit-planning computation + third-party criticality assessment. This slice is ALSO the trigger point for the R4 `shiremoot-core` extraction decision (see §2.6.5).

### §11.6 Slice 11 — Shiremoot Treasury (Pillar D, Q7)

FSCS £120k-cap constrained optimisation + FRN mapping across UK PRA-authorised licences + MIP solver + ISA 315 / ISA 540 audit replay infrastructure. Treasury allocation optimiser as the primary API.

### §11.7 Slice 12 — Shiremoot Advisory (services layer, NEW)

Methodology + engagement playbooks + reference-implementation demos + BoE/PRA/FCA deliverable templates. See §2.6.2 for full structure. In Slice 8 timeframe, Advisory exists only as a positioning note in `README.md` — Commit 10 includes this note.

---

## §12. Slice 8 SHIPPED definition of done (v2 updated)

The `slice-8-shipped` tag is applied only when EVERY item below is true:

- [ ] Commits 2–10 all landed on `main` with green CI
- [ ] `tests/integration/` passes on CI (H1, H1′, H2, H3, H4, **H5, H6** all met)
- [ ] `tests/determinism/` passes (cross-process byte-identical)
- [ ] `tests/calibration/` passes (ECE + Brier closed-form sanity)
- [ ] `scripts/run_slice_8_evaluation.py` produces valid JSON with ALL 7 hypotheses populated
- [ ] `scripts/generate_slice_8_report.py` produces valid Markdown report with explicit arXiv 2605.14067 reproduction statement
- [ ] `docs/shiremoot_finance_slice_8_scope.md` §1 marked `SHIPPED` + §12 "Research lineage reproduction" written
- [ ] `CHANGELOG.md` has `[0.2.0]` entry
- [ ] `README.md` references the SHIPPED tag + arXiv paper citation
- [ ] `ruff check` + `mypy` + `pytest --cov` across every module satisfies per-commit coverage targets
- [ ] No Finding 1–6 compliance regression
- [ ] **NEW: Kaggle dataset SHA pin recorded in `tests/fixtures/kaggle_bankruptcy.sha256`**
- [ ] **NEW: SMOTE + stacking + overfitting guard all exercised by at least one test each**

Only then does Slice 8.5 planning open.

---

## §13. Post-Slice-8 handoff to Slice 8.5 (Part B)

Once `slice-8-shipped` tag is live:

1. Part B companion doc `shiremoot_finance_slice_8_5_memo_decision.md` is delivered
2. Slice 8.5 scoping session opens
3. Pillars C / D deferred items remain deferred

Part B will specifically answer:
- Should MeMo (arXiv 2605.15156) be adopted for Pillar B regulatory RAG?
- If YES: does Pillar A Slice 8's interface need a `MeMoReadyBelief` extension?
- If NO or DEFER: traditional dense-RAG + MMR reranker plan for Slice 8.5

---

**End of Slice 8 Commits 2–10 Implementation Roadmap — version 2.0**

**v2.0 authoring note**: this revision integrates KS's established research lineage (arXiv 2605.14067 + MSc dissertation BUSN9860) that was missed in v1.0. SMOTE + stacked ensemble + CRISP-DM methodology + overfitting guard + Kaggle benchmark reproducibility are now first-class architectural requirements, not afterthoughts. Part B (`shiremoot_finance_slice_8_5_memo_decision.md`) follows separately.
