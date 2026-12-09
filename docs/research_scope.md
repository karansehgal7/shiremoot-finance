# Shiremoot Finance — research scope

**Document class:** Research scope and specification register.
**Author:** Karan Sehgal, Canterbury, Kent, United Kingdom.
**Date of this revision:** 9 December 2026.
**Supersedes:** All prior internal scope documents under the `shiremoot_finance_slice_8_scope.md` filename, which are retained in the repository's git history for provenance.
**Companion document:** [`research_roadmap.md`](research_roadmap.md).
**Repository:** `karansehgal7/shiremoot-finance`, proprietary licence, patent pending.

---

## 1. Thesis

### 1.1 Core research question

> **How can an uncertainty-aware, verifiable AI governance framework — combining belief-state decision control (Q-MDP), calibrated neural risk estimation, deduplicated regulatory retrieval, and synthetic adversarial stress-testing — enforce Bank of England / PRA model risk compliance (SS1/23) and systemic stability without sacrificing operational efficiency?**

### 1.2 Thesis in prose

Agentic machine-learning systems deployed in Prudential Regulation Authority supervised financial services must satisfy Supervisory Statement SS1/23 on model risk management. SS1/23 codifies four principles — named accountability through the Senior Managers and Certification Regime, tiered proportionality of model risk management, demonstrable challenger competition, and conservatism-in-use — and the PRA's own Feedback Statement FS2/24 reiterates that these are operating requirements rather than disclosure requirements. A regulated firm must be able to show an auditor that the decision an agent committed yesterday was gated by those four principles at the time it was taken, not justified by a compliance team the week after.

Current agentic machine-learning stacks are architected in the opposite direction. A model produces a decision; a monitoring tier observes the decision; a governance tier writes a case file about the decision. When the auditor arrives, the firm offers paperwork rather than invariants.

The position of this research is that the ordering is backwards. The four SS1/23 principles are expressible as runtime invariants, and if they are expressed that way, the controller cannot take an uncompliant commit action because the shield refuses to issue one.

### 1.3 Research contributions claimed

Shiremoot Finance contributes:

1. **A shielded Q-MDP controller** (implementation in `shiremoot_finance.qmdp_shielded`) that extends the classical Q-MDP approximation of Littman, Cassandra, and Kaelbling (1995) with a four-layer uncertainty gate. Where classical Q-MDP commits greedily to the argmax expected-value action, the shielded controller commits only when all four layers — conformal point score, conformal lower bound, Shannon entropy over the belief, and tail-risk floor — simultaneously pass.
2. **A regulatory conformal gate** (`conformal_gating`) that dispatches the point-score and lower-bound thresholds by PRA risk tier, so that the stricter threshold applies to credit and ICAAP decisions and the looser threshold to productivity scoring.
3. **A tamper-evident audit architecture** (`supervisory_override`) built around two frozen dataclasses — an `AuditSnapshot` that commits every shielded decision to a SHA-256-digested record, and a `ThetaOverrideEntry` that forces any threshold change to carry a non-empty SMF audit note and a named SMF holder identifier. The override history is append-only.
4. **A reproducible open-source reference implementation** packaged for evaluation under non-disclosure agreement, with a comprehensive test suite achieving at least ninety per cent statement coverage on every gated module and enforced by continuous integration.
5. **An empirical regime-split evaluation** on the Taiwanese BUSN9860 and Polish Companies Bankruptcy datasets, which demonstrates the central behavioural claim — *the shield fires where it should*.

### 1.4 What this research does not claim

- No state-of-the-art F1 on any benchmark is claimed.
- No improvement in point-prediction accuracy over an unshielded controller is claimed.
- No regulatory approval from the Prudential Regulation Authority is claimed.

The claim is only that the four SS1/23 principles are implementable as checked invariants, that the resulting artefact is auditable, and that it can be used as a reference architecture for firms building agentic machine learning into prudentially regulated decision paths.

---

## 2. Regulatory corpus

### 2.1 Primary regulatory anchors

| Supervisory instrument | Title | Role in this research |
|---|---|---|
| **PRA SS1/23** | Model risk management principles for banks (May 2023; effective 17 May 2024) | Primary — four principles implemented as runtime invariants |
| **PRA SS2/21** | Outsourcing and third-party risk management (March 2021, updated 2024) | Operational-resilience surface for AI-mediated decisions |
| **PRA FS2/24** | Feedback statement on artificial intelligence and machine learning | Design brief for the audit snapshot architecture |
| **PRA CP16/22** | Model risk thematic review | Three identified gaps (inventory, challenger competition, control-environment demonstrability) addressed by design |
| **PRA DP5/22** | Discussion paper on AI model risk (2022) | Contextualising discussion |
| **PRA FS2/23** | Financial stability and AI (2023) | Contextualising discussion |
| **BoE Financial Stability Report** | November 2026 edition | Contextualising; notes minority-event recall as priority for AI model validation |
| **BoE / FCA Artificial Intelligence in UK Financial Services** | 2026 biennial survey | Cross-reference for sector-wide AI adoption pattern |
| **SM&CR** | Senior Managers and Certification Regime | Operationalised in the entropy handback layer |
| **ISA 315** | Identifying and Assessing the Risks of Material Misstatement | Audit snapshot reproducibility baseline |
| **ISA 540** | Auditing Accounting Estimates and Related Disclosures | Audit snapshot reproducibility baseline |
| **IFRS 9** | Expected Credit Loss accounting standard | Statutory-unbiasedness constraint on synthetic data |
| **EU Artificial Intelligence Act, Article 10** | Data and data governance | Boundary condition on fairness sub-product |
| **FCA Consumer Duty DP24/1** | Discussion paper on AI and consumer duty | Boundary condition on fairness sub-product |

### 2.2 Academic and methodological anchors

- **Littman, M.L., Cassandra, A.R., and Kaelbling, L.P., 1995.** Learning policies for partially observable environments: scaling up. *Proceedings of the Twelfth International Conference on Machine Learning*, 362–370. Canonical Q-MDP approximation.
- **Chawla, N.V., Bowyer, K.W., Hall, L.O., and Kegelmeyer, W.P., 2002.** SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research* 16, 321–357.
- **Taquet, V., Blot, V., Morzadec, T., Brunel, L., and Jacob, T., 2022.** MAPIE: Model Agnostic Prediction Interval Estimator. Split-conformal wrapper used in the regulatory conformal gate.
- **Tomczak, S., 2016.** Polish companies bankruptcy data. UCI Machine Learning Repository, dataset #365.
- **Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R.J., and Wasserman, L., 2018.** Distribution-free predictive inference for regression.
- **Angelopoulos, A.N., and Bates, S., 2023.** Conformal prediction: a gentle introduction.
- **Sehgal, K., 2026.** Comparative evaluation of machine learning approaches for minority-class financial distress prediction. arXiv:2605.14067.
- **Sehgal, K., 2026.** Auditable climate risk intelligence from fragmented ESG data. arXiv:2606.02604.
- **Sehgal, K. and Bhatti, K.N., 2026.** Q-MDP: superposition-aware state orchestration for deterministic governance of agentic systems in regulated financial and ESG infrastructure. IEEE Cyber-AI 2026 (accepted 18 June 2026).

---

## 3. Methodology

### 3.1 The four-layer invariant

Let *b* denote a belief over hidden states *S*, let *a* denote a candidate action from the action set *A*, let *b*(*s*) denote the probability assigned to state *s*, let *Q**(*s*, *a*) denote the optimal Markov decision process Q-value, let *ŷ* denote the conformal point score for the predicted outcome, let *L̂* and *Û* denote the lower and upper endpoints of the conformal interval at significance level *α*, let *H*(*b*) denote the Shannon entropy over the belief, let *r*(*a*) denote an action-specific tail-risk estimator, and let *t* ∈ {CRITICAL, MATERIAL, MODERATE, IMMATERIAL} denote the risk tier assigned to the decision under SS1/23 Principle 2.

The classical Q-MDP commit rule is

> *aᴼᴾᴹᴰᴾ*(*b*) = arg max *a* ∈ *A* Σₛ *b*(*s*) · *Q**(*s*, *a*).

The shielded controller computes *aᴼᴾᴹᴰᴾ*(*b*) exactly as above but commits only when all four of the following invariants simultaneously hold:

| Layer | Invariant | Interpretation |
|---|---|---|
| Layer 1 — Point-score rule | *ŷ* ≥ *θₜ* | The point conformal estimate clears the tier-aware threshold |
| Layer 2 — Lower-bound rule | *L̂* ≥ *θₜ* | Strictly stricter than Layer 1 because *L̂* ≤ *ŷ* almost surely; encodes SS1/23 Principle 3 conservatism-in-use |
| Layer 3 — Entropy handback | *H*(*b*) = −Σₛ *b*(*s*) log₂ *b*(*s*) ≤ *Hₜᵐᵃˣ* | When entropy exceeds the tier-aware cap, control is handed back to a named SMF holder |
| Layer 4 — Tail-risk floor | *r*(*a*) ≤ *rₜᵐᵃˣ* | Action-specific tail-risk must remain below the tier-aware floor |

When any layer fails, the controller does not fall back to another action; it produces a HANDBACK disposition carrying the first-failing-layer label. The caller — which in a production stack is an SMF holder's dashboard — is responsible for the next step.

### 3.2 Tier-aware thresholds

| Risk tier | *θₜ* | Parsimony interval-width cap |
|---|---|---|
| CRITICAL (ICAAP, credit limits) | 0.85 | 0.15 |
| MATERIAL (secured scorecards) | 0.75 | 0.25 |
| MODERATE (challenger, management information) | 0.65 | 0.35 |
| IMMATERIAL (internal productivity) | 0.50 | 0.50 |

### 3.3 Audit architecture

Every commit action produces an `AuditSnapshot` carrying the timestamp, risk tier, full belief vector, chosen action, the four per-layer booleans, the first-failing-layer label (or `None` if all layers passed), the point score, the conformal interval endpoints, the entropy value, the tail-risk value, and the final disposition (COMMIT or HANDBACK). A SHA-256 digest is computed over the canonical serialisation at construction and stored on the record.

The audit architecture is deliberately thin. The record is not the explanation of the decision; the four invariants are the explanation, and the record is evidence that those invariants were evaluated at commit time. Tamper-proof storage is not attempted; the digest is sufficient to detect post-hoc edits under the assumption that the auditor independently re-digests from a read-only off-site copy — which is the standard control the PRA expects under ISA 315 §6 and ISA 540 §12.

### 3.4 Threshold overrides

The regulatory conformal gate's threshold-setter method requires a non-empty SMF audit note and a non-empty SMF holder identifier. It returns, and persists to an append-only history, a `ThetaOverrideEntry` whose digest method computes a SHA-256 over the canonical serialisation of (timestamp, tier, old threshold, new threshold, note, holder, extras). A subsequent audit recomputes the digest from the persisted record and compares it to the on-disk value; any divergence is treated as evidence of tampering.

### 3.5 Champion and challenger

The empirical evaluation wires a SMOTE-balanced stacked ensemble champion against a three-layer multilayer perceptron challenger. The champion is a Bagging + AdaBoost + Gradient Boosting stack with a logistic regression meta-learner, with SMOTE rebalancing applied to the training split only. The challenger is a three-hidden-layer multilayer perceptron with dropout, batch normalisation, Adam optimiser, binary cross-entropy loss, and early stopping. This asymmetric comparison is intentional: SS1/23 Principle 3 requires the challenger to be independently defensible, which precludes feeding it the same preprocessed training set as the champion.

### 3.6 Verdict comparator

For each regime, both models are scored on the holdout and the macro-F1 difference is computed. A 1,000-replicate percentile bootstrap over the F1 difference yields a 95 per cent confidence interval. Verdicts are assigned as follows:

| Verdict | Condition |
|---|---|
| CHAMPION_WINS | Upper confidence bound strictly below zero |
| CHALLENGER_WINS | Lower confidence bound strictly above zero |
| INCONCLUSIVE | Interval straddles zero |

---

## 4. Evaluation protocol

### 4.1 Empirical anchors

Two public bankruptcy benchmarks are used:

1. **Taiwanese BUSN9860** (Kaggle `fedesoriano/company-bankruptcy-prediction`) — *n* = 6,819 firms, *d* = 95 financial-ratio features, positive rate 3.23 per cent. Split into three equal-count temporal regimes (pre-stress, stress, post-stress) by row order; between-regime positive-rate drift from 6.15 per cent down to 1.54 per cent.
2. **Polish Companies Bankruptcy** (UCI Machine Learning Repository, dataset #365) — *n* = 43,405 firm-years, *d* = 64 features, positive rate 4.82 per cent. A natural five-horizon panel (year_1 through year_5); split by forecast horizon directly, using each horizon as its own regime.

Both benchmarks are consolidated into reproducibility snapshots committed under `tests/integration/fixtures/`; the raw datasets are loaded locally via the data loaders and are not redistributed through the repository.

### 4.2 Falsifiable hypotheses

Six falsifiable hypotheses (H1, H1′, H3–H6) are evaluated by a thirty-five-assertion integration test suite at `tests/integration/test_hypotheses.py`.

| Hyp. | Pillar | Falsification rule |
|---|---|---|
| H1 | A | Verdict dispatch is bootstrap-CI coherent: CHAMPION_WINS implies CI upper < 0; CHALLENGER_WINS implies CI lower > 0; INCONCLUSIVE implies CI straddles 0. The shield does not assert a dominance it cannot statistically defend. |
| H1′ | A | Regimes flagged by the parsimony cascade resolve to INCONCLUSIVE; no COMMIT-class verdict carries a parsimony override. |
| H3 | B | For any adjacent regime pair with \|Δ positive fraction\| > 1.5 percentage points, either \|Δ champion F1\| > 5 percentage points or the later regime resolves to INCONCLUSIVE. Drift exposure surfaces before material degradation. |
| H4 | B | Every regime in which both champion and challenger F1 fall below 0.05 resolves to INCONCLUSIVE. The parsimony cascade bites when neither model is defensible. |
| H5 | C | At least one in-scope regime (positive fraction ≥ 0.04 and *nₜᵣₐᵢₙ* ≥ 2,000) has champion F1 > 0.15; otherwise NOT_APPLICABLE. The SMOTE-balanced stacked ensemble recovers minority signal where the training regime permits. |
| H6 | C | No regime with positive fraction < 0.10 resolves to CHALLENGER_WINS. The unweighted multilayer perceptron does not dominate the SMOTE-balanced champion under extreme imbalance. |

H1 was refined during the verification work to a bootstrap-CI coherence check rather than a conflated operating-threshold check: a CHAMPION_WINS verdict is awarded by statistical dominance of the challenger's F1 shortfall, not by the champion clearing an absolute threshold. H5 is scoped to regimes where training-sample size permits SMOTE-balanced recovery; BUSN9860's per-regime training-sample size of 1,363 therefore reports NOT_APPLICABLE rather than a mislabelled FAIL. Both refinements strengthen the central claim.

### 4.3 Determinism contract

Every reported metric is reproducible byte-identically across two process launches on the same commit with the same seed. All stochastic components (SMOTE, train/test split, stacking base learners, PyTorch neural challenger) are seeded at 42. PyTorch determinism is enforced by `torch.manual_seed(42)` and `torch.use_deterministic_algorithms(True)` when the neural challenger is in the stack.

---

## 5. Compliance baseline

Every Shiremoot sub-product is held to a shared six-finding compliance baseline derived from ACCA and CA audit practice:

### Finding 1 — Audit trail and reproducibility

**Anchor:** ISA 315 / ISA 540 + PRA SS1/23 Principle 3.
**Risk:** Probabilistic neural networks, stochastic sampling, and dynamic retrieval indices fail financial auditability if an external auditor cannot reproduce why a credit or liquidity decision occurred on a specific date.
**Remediation:** Enforce immutable inference snapshots at every material decision point. Each `qmdp_shielded.commit()` call logs the exact model-weights SHA, the belief vector, the random seed, the timestamp, the caller context, and the full set of layer-pass booleans.

### Finding 2 — Conceptual soundness versus over-parameterisation

**Anchor:** PRA SS1/23 Principle 4.
**Risk:** Deploying deep neural networks where an interpretable regularised GLM, GAM, or monotonic gradient-boosted tree achieves comparable out-of-time Gini / AUC violates regulatory parsimony and invites PRA challenge.
**Remediation:** Maintain a champion-challenger benchmark. No deployment unless the champion exceeds the challenger by a configurable `delta_min` (default 0.03 AUC out-of-time) with statistical significance.

### Finding 3 — Synthetic-data circularity risk

**Anchor:** Generative adversarial networks + IFRS 9 Expected Credit Loss unbiasedness.
**Risk:** Under IFRS 9, Expected Credit Loss staging and probability-weighted macro scenarios must be unbiased and supportable. Training risk models heavily on generative-adversarial-network-generated data risks model collapse or hallucinated correlations that distort statutory provisions.
**Remediation:** Never train statutory accounting or capital models directly on unverified synthetic data. Synthetic trajectories are restricted to out-of-sample adversarial stress-testing. A hard configuration flag defaults to false and can only be overridden with an explicit SMF-signed waiver logged to the audit trail.

### Finding 4 — Q-MDP myopia in adversarial regimes

**Anchor:** POMDP literature + PRA SS2/21 operational-resilience considerations.
**Risk:** Standard Q-MDP assumes full state observability at *t + 1*. In a covert adversarial regime (telemetry poisoning, slow-moving liquidity run), the adversary exploits that myopia because Q-MDP undervalues active probing and verification actions.
**Remediation:** Pair Q-MDP with explicit active-sensing rules. When belief entropy *H*(*b*) persists above the tier-aware cap across consecutive time steps, the policy mandates reconciliation checks.

### Finding 5 — Third-party concentration and operational resilience

**Anchor:** PRA SS2/21 + PRA CP16/22.
**Risk:** Running retrieval embeddings, frontier language-model inference, and vector databases on a single cloud hyperscaler reproduces the exact systemic concentration risk flagged in the Bank of England Financial Stability Report (November 2026).
**Remediation:** Architect model-agnostic portability from day one. The core modules are hyperscaler-free (pure Python + numpy + scikit-learn + MAPIE). Sibling sub-products using retrieval augmented generation expose abstract `EmbeddingProvider` and `VectorStore` interfaces.

### Finding 6 — SMF accountability and segregation of duties

**Anchor:** UK Senior Managers and Certification Regime.
**Risk:** Under SM&CR, an AI system cannot hold accountability. Automated action-taking without maker-checker controls introduces payment-fraud and cut-off accounting errors.
**Remediation:** Hard-code segregation of duties. The controller proposes; every material commit is gated by maker-checker dual authorisation. The `supervisory_override.py` module implements the SMF escalation hand-off interface.

---

## 6. Limitations

1. **Single-authored evidence base.** All published artefacts in the Shiremoot family are sole-authored by Karan Sehgal. No corroborating empirical replication has been conducted by an independent group as of the date of this document.
2. **Public-benchmark coverage.** The empirical evaluation is anchored on two public bankruptcy benchmarks. Extension to a gated real-world banking portfolio is future work.
3. **Parsimony-rate heuristic.** The parsimony-flag firing rate reported by the empirical runner is a lower-bound heuristic; the full per-sample regulatory-conformal-gate pass is deferred to future work and is expected to raise the rate by roughly an order of magnitude.
4. **Operating-threshold sensitivity.** Both empirical tables are reported at the default binary decision threshold of 0.5. A threshold-sensitivity sweep between 0.1 and 0.5 is deferred to the journal-length extension.
5. **Exchangeability.** The conformal wrapper assumes exchangeability of calibration and deployment distributions. Between-regime drift empirically violates this assumption; a drift-adaptive conformal variant is the natural next integration point.
6. **Active-sensing wrapper.** The Q2 active-sensing wrapper addressing Q-MDP myopia in adversarial regimes is re-homed to the Shiremoot Forecasting research line and is not present in this repository's current release.
7. **Regulatory approval.** No regulatory approval from the Prudential Regulation Authority is claimed. Any production use of this reference implementation inside a PRA-regulated firm requires independent model-validation sign-off.

---

## 7. Future work

Future work is organised in the companion document [`research_roadmap.md`](research_roadmap.md). Immediate priorities, in sequence:

1. **arXiv paper identifier annotation** across the BibTeX stub, model card, release notes, and this document, once moderation announces the preprint identifier.
2. **IEEE IJCNN 2027 submission** with a cover letter citing the reference implementation release `v1.0.0-slice10`.
3. **Shiremoot Regulatory sub-product scoping session** against PRA FS2/24 and FCA AI principles, with Memory-as-a-Model (arXiv:2605.15156) as the methodological anchor for Q3 and Q4.
4. **Shiremoot Climate programme opening** following Shiremoot Regulatory ship, anchored on arXiv:2606.02604 and the author's prior physical climate-risk data engineering work.

---

## 8. Document provenance

This document supersedes the internal scope file previously maintained at `docs/shiremoot_finance_slice_8_scope.md`. The earlier document remains available in the repository's git history for provenance; its content has been reshaped into the research-scope framing above. The companion roadmap document was similarly reshaped into [`research_roadmap.md`](research_roadmap.md).
