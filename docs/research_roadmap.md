# Shiremoot research programme — roadmap

**Document class:** Research programme roadmap.
**Author:** Karan Sehgal, Canterbury, Kent, United Kingdom.
**Date of this revision:** 9 December 2026.
**Supersedes:** All prior internal planning documents under the `shiremoot_finance_slice_8_commit_roadmap.md` filename, which are retained in the repository's git history for provenance.
**Companion document:** [`research_scope.md`](research_scope.md).

---

## Preface

This document sets out the forward research programme of which `shiremoot-finance` is the first implementation artefact. It is organised by research horizon rather than by implementation sprint, and it is written to the standard of a research-programme registration document rather than a software project tracker. The programme's intellectual anchor is Karan Sehgal's broader published research on uncertainty-aware machine learning for regulated decision-making; its institutional anchor is the Bank of England and Prudential Regulation Authority supervisory framework for artificial intelligence in UK financial services.

The programme is articulated across three horizons.

---

## Horizon 1 — Completed research

### Shiremoot Finance Pillar A (reference implementation)

Shiremoot Finance is the first of eight planned sub-products in the Shiremoot research family. Its scope is Pillar A of the four-pillar architecture: a shielded Q-MDP controller that enforces the four PRA SS1/23 principles as runtime invariants rather than post-hoc governance overlays.

**Delivered research outputs:**

1. An executable reference implementation of the four-layer shielded gate (`shiremoot_finance.qmdp_shielded`), together with a calibrated belief estimator (`belief_estimator`), a tier-aware regulatory conformal gate (`conformal_gating`), a tamper-evident audit architecture (`supervisory_override`), and empirical evaluation machinery (`empirical_runner`, `regime_splitter`, `drift_detector`, `hypotheses`).
2. A thirty-five-assertion falsifiable hypothesis test suite encoding six hypotheses (H1, H1′, H3, H4, H5, H6) about the controller's behaviour under regime-split drift, parsimony flagging, minority-class recovery, and extreme imbalance.
3. An empirical evaluation on two public bankruptcy benchmarks — the Taiwanese BUSN9860 dataset (6,819 firms, three temporal regimes) and the Polish Companies Bankruptcy dataset (43,405 firms, five forecast-horizon regimes).
4. A methods paper — *A Shielded Q-MDP Controller with Verifiable Audit Invariants for Partially Observable Decision Systems under PRA SS1/23* — submitted to arXiv on 9 December 2026 (announcement pending).
5. A Hugging Face-format model card describing the controller as a research artefact.

**Reference commit anchor:** `96336e5` (release `v1.0.0-slice10`).

**Research question answered:**

> Can the four PRA SS1/23 principles — named accountability, tiered proportionality, challenger competition, conservatism-in-use — be expressed as checked runtime invariants such that an agentic machine-learning controller cannot take an uncompliant commit action?

**Headline empirical finding:** *the shield fires where it should*. Under severe class imbalance and the SS1/23-mandated conservative operating threshold, the controller refuses to commit on regimes that neither champion nor challenger can defend on a bootstrap confidence interval, and verdict distribution tracks operating difficulty across jurisdictions.

### Prior published research providing methodological lineage

The programme builds on a two-paper lineage of published research by the same author:

- **Sehgal, K., 2026.** *Comparative Evaluation of Machine Learning Approaches for Minority-Class Financial Distress Prediction*. arXiv:2605.14067 — establishes SMOTE-rebalanced stacked ensembles as the top-performing configuration for financial distress prediction under approximately three per cent class imbalance.
- **Sehgal, K., 2026.** *Auditable Climate Risk Intelligence from Fragmented ESG Data*. arXiv:2606.02604 — establishes the deterministic orchestration and imbalance-aware learning machinery that is generalised in the present programme from physical climate risk into financial services governance.
- **Sehgal, K. and Bhatti, K.N., 2026.** IEEE Cyber-AI 2026 Submission #4554 (accepted 18 June 2026) — introduces the Q-MDP framework for superposition-aware state orchestration whose shielded variant is the subject of Horizon 1.

---

## Horizon 2 — Research in flight

### arXiv v1 preprint (dispatched 9 December 2026)

The methods paper is under arXiv moderation. On announcement it will be the primary citation anchor for the Shiremoot Finance reference implementation. A v2 revision was dispatched immediately after v1 to replace the Pillar A architecture figure with a clean conceptual diagram (the v1 figure inadvertently preserved internal planning labels).

### IJCNN 2027 submission

The Shielded Q-MDP methods paper is prepared for submission to IEEE IJCNN 2027. Submission window is expected in January to February 2027 for the July 2027 conference. The paper's PRA SS1/23 anchoring, bootstrap-CI verdict comparator, and falsifiable hypothesis verification protocol are positioned for the trust, safety, and governance track.

### NeurIPS / ICLR / AAAI 2027 workshop candidates

Workshop venues for 2027 cycles are expected to open calls for papers between January and March 2027. Target thematic areas include safe reinforcement learning, trustworthy machine learning for regulated industries, and AI governance evaluation. A compressed workshop variant of the methods paper is maintained in `docs/papers/shielded_qmdp_workshop.tex` for such opportunities.

### IEEE TNNLS and TAI journal extensions

The journal-length extensions are planned as follow-ups once Shiremoot Finance's multi-jurisdiction regulatory loader (planned in the next sub-product) lands. The TNNLS extension emphasises the mathematical foundations of the four-layer gate; the TAI extension emphasises cross-jurisdictional systems integration.

---

## Horizon 3 — Planned research programme

The Shiremoot family comprises eight independent sub-products, each with its own repository, its own thesis, and its own publication plan. The dependency relationships between them are set out below.

### Sub-product 1 — Shiremoot Regulatory

**Repository:** `shiremoot-regulatory`.
**Scope:** Memory-as-a-Model distillation and deduplicated retrieval augmented generation with Group Relative Policy Optimisation over the Prudential Regulation Authority, Financial Conduct Authority, European Banking Authority, and Bank of England regulatory corpora.
**Research questions:**
- Q3. Under what retrieval-citation-faithfulness guarantees can a retrieval-augmented language model system be operated inside a PRA-regulated model inventory?
- Q4. Does a Group Relative Policy Optimisation objective improve auditability compared with supervised fine-tuning on the same corpus?
**Regulatory anchors:** PRA FS2/24; FCA AI principles.
**Methodological anchor:** MeMo (Memory-as-a-Model), arXiv:2605.15156.
**Dependency:** Depends only on the shared compliance baseline; no code dependency on Shiremoot Finance.
**Target venue:** NeurIPS Safe ML or workshop, conditional on 2027 call for papers.

### Sub-product 2 — Shiremoot Fairness

**Repository:** `shiremoot-fairness`.
**Scope:** AIF360 financial-services-grade fairness audit with challenger-champion out-of-time validation on protected-attribute-bearing datasets.
**Research questions:**
- Q5. Does a protected-attribute-aware challenger meaningfully reduce group-wise disparity on PRA-regulated credit decisions while preserving aggregate accuracy?
**Regulatory anchors:** EU Artificial Intelligence Act Article 10; FCA Consumer Duty DP24/1; US Equal Employment Opportunity Commission jurisprudence.
**Dependency:** Depends on the shared `shiremoot-core` extraction decision (see Shared Foundation below).
**Target venue:** ACM FAccT or IEEE TNNLS fairness special issue.

### Sub-product 3 — Shiremoot Stress

**Repository:** `shiremoot-stress`.
**Scope:** Conditional Wasserstein GAN with gradient penalty (WGAN-GP) synthetic stress-testing on UK tail regimes (2008 global financial crisis; 2020 dash-for-cash; 2022 liability-driven investment gilt shock).
**Research questions:**
- Q6. Can arbitrage-consistent synthetic stress trajectories generated by a WGAN-GP conditioned on historical UK tail regimes reliably stress-test a shielded Q-MDP controller without introducing synthetic-data circularity?
**Regulatory anchors:** PRA SS1/23 Principle 4 (continuous monitoring); IFRS 9 Expected Credit Loss unbiasedness.
**Dependency:** Depends on Shiremoot Fairness for the challenger model baseline.
**Target venue:** IEEE TCDS or Journal of Financial Stability.

### Sub-product 4 — Shiremoot Cyber

**Repository:** `shiremoot-cyber`.
**Scope:** CP16/22 operational resilience with sovereign open-weight model distillation (via GRPO reward shaping from Shiremoot Regulatory).
**Research questions:**
- Q8. Under what distillation protocol can a sovereign open-weight language model reproduce the regulatory-corpus retrieval quality of a hyperscaler-hosted frontier model?
**Regulatory anchors:** PRA CP16/22; PRA SS2/21.
**Dependency:** Depends on Shiremoot Regulatory for the GRPO pipeline; is also the decision point for the `shiremoot-core` extraction.
**Target venue:** IEEE TAI or workshop paper.

### Sub-product 5 — Shiremoot Treasury

**Repository:** `shiremoot-treasury`.
**Scope:** Financial Services Compensation Scheme (FSCS) Firm Reference Number (FRN) mapped constrained liquidity optimisation with ISA 315/540 audit replay.
**Research questions:**
- Q7. Can a mixed-integer programme over UK PRA-authorised banking licences achieve zero FSCS principal-plus-interest breaches above the £85,000 cap while maximising risk-adjusted yield?
**Regulatory anchors:** FSCS; ISA 315; ISA 540.
**Dependency:** Depends on Shiremoot Finance's audit snapshot architecture.
**Target venue:** Journal of Banking and Finance or Quantitative Finance.

### Sub-product 6 — Shiremoot Forecasting

**Repository:** `shiremoot-forecasting`.
**Scope:** Tiered time-series governance under PRA SS1/23 — ARIMA and SARIMA as white-box champions for low-risk flows; Prophet for calendar-heavy operational flows; LSTM as a high-risk guardrailed challenger with SHAP divergence alerts, extrapolation sanity checks, and persistent model assessment sunset rules.
**Research questions:**
- Q9. Can time-series model selection under SS1/23 Principle 2 materiality tiering be operationalised as a routing decision governed by stationarity, seasonality, structural-break count, and non-linearity profiles?
- Q10. Does a Diebold-Mariano beats-simple gate paired with Page-Hinkley CUSUM, Ljung-Box, Bai-Perron, Population Stability Index, and vintage-revision ninety-fifth-percentile re-estimation triggers constitute a sufficient champion-challenger discipline for a time-series model inventory?
**Regulatory anchors:** PRA SS1/23 Principles 2, 3, 4 (model routing by series profile; champion-challenger; re-estimation triggers).
**Dependency:** Depends on the shared regime-split and drift-detector machinery via the `shiremoot-core` extraction; expected to stand up after Shiremoot Cyber ships.
**Target venue:** Separate IEEE / journal paper — *Tiered Time-Series Forecasting under PRA SS1/23: ARIMA/SARIMA/Prophet/LSTM as a Model-Risk-Governed Suite*.

### Sub-product 7 — Shiremoot Advisory

**Repository:** `shiremoot-advisory`.
**Scope:** Methodology, engagement playbooks, reference-implementation demonstrations consuming Shiremoot Finance / Regulatory / Fairness / Stress / Cyber / Treasury / Forecasting via their public APIs, and PRA / FCA deliverable templates.
**Research questions:** None in the empirical sense; this sub-product is an applied-research vehicle for translating the programme into regulatory advisory engagements.
**Regulatory anchors:** The full BoE / PRA / FCA supervisory corpus.
**Dependency:** Depends on at least two shipped sub-products before it is meaningful; expected after Shiremoot Regulatory lands.
**Target venue:** Bank of England Staff Working Papers; consultancy engagements under non-disclosure.

### Parallel programme — Shiremoot Climate

A separate research lane operates under the shared Shiremoot parent brand against PRA SS3/19 (climate financial risk) and the ISSB / CSRD / TCFD disclosure frameworks. Two initial sub-products are planned:

- **Shiremoot Climate Core** — SS3/19 + ESG fragmented-data orchestration + Scope 1/2/3 single-source-of-truth validation, anchored on Sehgal (2026) arXiv:2606.02604 and on the author's physical climate-risk data engineering work at SustainGRC (June 2025 to March 2026) for DCarbon Global.
- **Shiremoot Climate Scope3** — supply-chain Scope 3 methodology, anchored on the 68,000-record WRI Aqueduct 4.0 and ThinkHazard consolidation work from the same engagement.

The Climate lane opens after Shiremoot Regulatory ships, in order to protect single-author programme bandwidth.

### Shared foundation — `shiremoot-core` extraction decision

**Repository (planned):** `shiremoot-core`.
**Scope:** The shared primitives consumed by three or more sub-products — audit snapshot architecture, four-layer gate protocol, drift detector interfaces, regime splitter abstractions, bootstrap comparator, empirical runner skeleton.
**Decision point:** The extraction is deferred until the code-reuse pattern across sub-products stabilises; it is anchored to the Shiremoot Cyber sub-product as the expected trigger point. The anti-pattern to be avoided is premature abstraction; the invariant that forces the extraction is the appearance of the third copy of a shared primitive across independent sub-products.

---

## Dependency graph between sub-products

```
Shiremoot Finance (shipped)
    │
    ├──► Shiremoot Regulatory (independent ─ shared compliance baseline only)
    │        │
    │        └──► Shiremoot Cyber (depends on Regulatory's GRPO pipeline)
    │                 │
    │                 └──► shiremoot-core extraction trigger
    │                           │
    │                           ├──► Shiremoot Forecasting (depends on shared regime/drift)
    │                           └──► Shiremoot Fairness (depends on shared primitives)
    │                                    │
    │                                    └──► Shiremoot Stress (depends on Fairness challenger baseline)
    │
    └──► Shiremoot Treasury (depends on Shiremoot Finance's audit snapshot architecture)
    
Shiremoot Advisory (depends on at least two shipped sub-products)

Shiremoot Climate Core ─── Shiremoot Climate Scope3  (parallel lane; opens after Regulatory ships)
```

---

## Publication ladder

| Order | Venue | Deadline window | Status |
|---|---|---|---|
| 1 | arXiv preprint (methods paper) | — | Dispatched 9 December 2026; moderation pending |
| 2 | arXiv v2 revision (figure cleanup) | — | Dispatched 9 December 2026 |
| 3 | IEEE IJCNN 2027 (conference) | January – February 2027 | Submission in preparation |
| 4 | ICLR 2027 / AAAI 2027 / IASEAI 2027 workshop (compressed companion) | January – March 2027 | Scouting calls for papers |
| 5 | IEEE TNNLS (journal-length extension) | Rolling | Follows Shiremoot Regulatory ship |
| 6 | IEEE TAI (multi-jurisdiction systems paper) | Rolling | Follows Shiremoot Regulatory ship |
| 7 | Shiremoot Regulatory methods paper | 2027 target | Follows Shiremoot Regulatory ship |
| 8 | Shiremoot Fairness methods paper | 2027–2028 target | Follows Shiremoot Fairness ship |
| 9 | Shiremoot Stress methods paper | 2027–2028 target | Follows Shiremoot Stress ship |
| 10 | Shiremoot Forecasting methods paper — *Tiered Time-Series Forecasting under PRA SS1/23* | 2028 target | Follows Shiremoot Forecasting ship |
| 11 | Bank of England Staff Working Paper (Shiremoot Advisory practitioner note) | Rolling | Follows at least two sub-product ships |

---

## Evidence compounding — RAEng Route 4 and Royal Society Global Talent

The programme's design places each sub-product as an independently defensible research contribution that compounds across two parallel UK endorsement routes:

- **Royal Academy of Engineering — Global Talent, Route 4** (application URN2026RAE0351, currently under evaluation by the endorsing body). The applied-engineering framing of the programme — reference implementations, reproducibility artefacts, PRA-aligned regulatory evidence, continuous integration gates — maps directly to the RAEng Route 4 "exceptional promise" criteria.
- **Royal Society — Global Talent** (parallel application in preparation). The scientific-research framing of the programme — Q-MDP mathematical foundations, bootstrap-CI falsifiable hypothesis verification, publication ladder across IEEE / ACM / Royal Society venues — maps to the Royal Society's "world-leading research" criteria.

Every artefact in this repository, and in every sibling sub-product repository, is structured as sole-independent-contribution evidence. External pull requests on core modules are not accepted; contributions to tests, documentation, and scripts may be accepted under a signed Contributor Licence Agreement.

---

## Research-integrity commitments

1. **Citation faithfulness.** Every empirical claim references its primary source; every regulatory claim references the supervisory document by number and section.
2. **Temporal correctness.** No document cites a future commit or a future publication as if it had landed.
3. **Abstention under uncertainty.** Where a hypothesis is not yet empirically verified, the document says so.
4. **Determinism attestation.** Every reported metric is reproducible byte-identically across two process launches on the same commit with the same seed.
5. **Research lineage reproducibility.** Dataset versions are pinned by SHA-256; hyperparameters are documented at the function signature; random seeds are fixed at module scope.

---

## Document provenance

This document supersedes the internal planning file previously maintained at `docs/shiremoot_finance_slice_8_commit_roadmap.md`. The earlier document remains available in the repository's git history for provenance; its content has been reshaped into the research-programme framing above. The scope document that accompanied it has been similarly reshaped into [`research_scope.md`](research_scope.md).
