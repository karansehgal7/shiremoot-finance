# Shiremoot Finance

> **Shiremoot Finance** is a reference implementation of governance-orchestrated artificial intelligence for auditable model risk management in Prudential Regulation Authority (PRA) supervised financial services. The name derives from Old English *scīr-gemōt* — the pre-Norman county assembly where Crown law, tax, and justice were administered at the regional level, and the institutional ancestor of modern English magistrates, Crown Courts, and the Bank of England's regional governance tradition. The same institutional standard — verifiable, auditable, accountable to a named supervisor — is applied to agentic AI decisions in UK regulated finance.

**License:** Proprietary — source available for named evaluation only. See [`LICENSE`](LICENSE). © Karan Sehgal 2026. All rights reserved. Patent pending.

**Research anchor:** Methods paper *A Shielded Q-MDP Controller with Verifiable Audit Invariants for Partially Observable Decision Systems under PRA SS1/23* (Sehgal, 2026). arXiv preprint pending moderation announcement.

**Repository role:** First implementation artefact of the Shiremoot research programme. Implements the four-pillar architecture's Pillar A (shielded Q-MDP control) together with its complete audit, conformal gating, falsifiable hypothesis test suite, and empirical evaluation machinery.

---

## 1. Research question

> **How can an uncertainty-aware, verifiable AI governance framework — combining belief-state decision control (Q-MDP), calibrated neural risk estimation, deduplicated regulatory retrieval, and synthetic adversarial stress-testing — enforce Bank of England / PRA model risk compliance (SS1/23) and systemic stability without sacrificing operational efficiency?**

Seven supporting research questions are enumerated in [`docs/research_scope.md`](docs/research_scope.md); the forward research programme is set out in [`docs/research_roadmap.md`](docs/research_roadmap.md).

## 2. Regulatory framing

Shiremoot Finance is engineered against the four Prudential Regulation Authority supervisory frameworks that currently shape agentic AI in UK regulated finance, together with the Senior Managers and Certification Regime (SM&CR) and the International Standards on Auditing applicable to model governance.

| Framework | Title | Role in this repository |
|---|---|---|
| **PRA SS1/23** | Model risk management principles for banks (May 2023; effective 17 May 2024) | Primary anchor: four principles — named accountability, tiered proportionality, challenger competition, conservatism-in-use — implemented as runtime invariants in the four-layer gate |
| **PRA SS2/21** | Outsourcing and third-party risk management (March 2021, updated 2024) | The shielded commit path provides a verifiable control surface for AI-mediated decisions under SS2/21 §3 |
| **PRA FS2/24** | Feedback statement on artificial intelligence and machine learning | FS2/24's framing of SS1/23 as operating requirements rather than disclosure requirements is the design brief for the audit snapshot architecture |
| **PRA CP16/22** | Model risk thematic review | The three gaps identified in CP16/22 — model inventory, challenger competition, control-environment demonstrability — are addressed by design rather than by post-hoc audit |
| **SM&CR** | Senior Managers and Certification Regime | Operationalised in the entropy handback layer: control is transferred to a named Senior Manager Function (SMF) holder when belief disperses above the tier-aware threshold |
| **ISA 315 / ISA 540** | International Standards on Auditing — identifying and assessing risks of material misstatement; auditing accounting estimates | Audit snapshot architecture produces tamper-evident per-decision records satisfying ISA 315 §6 and ISA 540 §12 reproducibility requirements |

## 3. Architectural overview — the four-layer invariant

The controller composes four invariant layers over the classical Q-MDP approximation of Littman, Cassandra, and Kaelbling (1995). A commit action lands only when all four invariants hold simultaneously; any failure routes to HANDBACK carrying the first-failing-layer label, which is persisted in a tamper-evident audit snapshot.

Let *b* denote a belief over hidden states *S*, let *a* denote a candidate action from the action set *A*, let *ŷ* denote the conformal point score for the predicted outcome, let *L̂* and *Û* denote the lower and upper endpoints of the conformal interval at significance level *α*, and let *t* ∈ {CRITICAL, MATERIAL, MODERATE, IMMATERIAL} denote the risk tier assigned to the decision under SS1/23 Principle 2.

| Layer | Invariant | Mathematical form | Regulatory anchor |
|---|---|---|---|
| **Layer 1** — Point-score rule | *ŷ* ≥ *θₜ* | Tier-aware conformal point estimate must clear the tier threshold | SS1/23 Principle 2 (proportionality) |
| **Layer 2** — Lower-bound rule | *L̂* ≥ *θₜ* | Strictly stricter than Layer 1, because *L̂* ≤ *ŷ* almost surely | SS1/23 Principle 3 (conservatism-in-use) |
| **Layer 3** — Entropy handback | *H*(*b*) = −Σₛ *b*(*s*) log₂ *b*(*s*) ≤ *Hₜᵐᵃˣ* | Shannon entropy over the belief must remain bounded; otherwise control is transferred to a named SMF holder | SS1/23 Principle 1 (named accountability) + SM&CR |
| **Layer 4** — Tail-risk floor | *r*(*a*) ≤ *rₜᵐᵃˣ* | Action-specific tail-risk estimator (for instance the *α*-quantile of the posterior over expected loss) must remain bounded | SS1/23 Principle 4 (continuous monitoring) |

### Tier-aware thresholds

| Risk tier | *θₜ* | Parsimony interval-width cap |
|---|---|---|
| CRITICAL (ICAAP, credit limits) | 0.85 | 0.15 |
| MATERIAL (secured scorecards) | 0.75 | 0.25 |
| MODERATE (challenger, management information) | 0.65 | 0.35 |
| IMMATERIAL (internal productivity) | 0.50 | 0.50 |

### Audit architecture

Every commit action produces an `AuditSnapshot` carrying the timestamp, risk tier, full belief vector, chosen action, the four per-layer booleans, the first-failing-layer label (or `None` if all layers passed), the point score, the conformal interval endpoints, the entropy value, the tail-risk value, and the final disposition (COMMIT or HANDBACK). A SHA-256 digest is computed over the canonical serialisation at construction and stored on the record; independent re-digest from a read-only off-site copy provides the tamper check expected by PRA supervisory review.

Threshold overrides require a non-empty SMF audit note and a named SMF holder identifier; the override history is append-only.

See [`docs/research_scope.md`](docs/research_scope.md) for the full architectural specification.

## 4. Package structure

The `shiremoot_finance/` package exposes the following modules, ordered by the controller's execution path:

| Module | Role |
|---|---|
| `regulatory_loader` | Loads SS1/23-shaped model inventories from CSV with Pydantic v2 validation |
| `supervisory_override` | Threshold-override machinery with mandatory SMF audit notes and tamper-evident digest chain |
| `risk_breach_probability` | Tail-risk estimation with synthetic-data circularity guard |
| `qmdp_shielded` | Four-layer gate implementation with Shannon-entropy handback |
| `belief_estimator` | SMOTE-balanced stacked ensemble with calibrated probability estimates and overfitting guard |
| `conformal_gating` | Regulatory conformal gate with tier-aware *θ* dispatch and parsimony cascade |
| `nn_challenger` | Three-layer multilayer perceptron for champion–challenger benchmark |
| `data_loader` / `data_loader_polish_patch` | Dataset loaders for BUSN9860, Polish Companies Bankruptcy, and synthetic benchmarks |
| `drift_detector` | Population Stability Index, Kolmogorov–Smirnov, and ADWIN drift detectors |
| `regime_splitter` | Temporal, synthetic-regime, and drift-breakpoint splitters |
| `empirical_runner` | Per-regime bootstrap orchestration and verdict dispatch |
| `hypotheses` | Falsifiable hypothesis evaluators (H1, H1′, H3–H6) |

Statement coverage is enforced at a lower bound of 90 per cent per module by continuous integration, which also runs static type checking and lint analysis on every revision.

## 5. Implementation milestones

Each entry below corresponds to a merged pull request on `main`. Commit SHAs are the citation anchors for the reference implementation; the `v1.0.0` release corresponds to the paper's reported empirical tables.

| Milestone | Module(s) delivered | Commit SHA | Pull request |
|---|---|---|---|
| Four-layer gate | `qmdp_shielded` | `95cb010` | — |
| Belief estimator | `belief_estimator` | `59d8e93` | — |
| Regulatory conformal gate | `conformal_gating` | `5d0e95c` | PR #1 |
| Neural challenger and data loader | `nn_challenger`, `data_loader` | `17e1314` | PR #2 |
| Drift detector, regime splitter, empirical runner | `drift_detector`, `regime_splitter`, `empirical_runner`, `data_loader_polish_patch` | `506f3dc` | PR #3 |
| Methods-paper empirical evaluation | `docs/papers/shielded_qmdp_methods_paper.tex` + 3 TikZ figures | `146e59c` | PR #4 |
| Falsifiable hypothesis test suite (H1–H6) | `hypotheses` + `tests/integration/test_hypotheses.py` | `02c7d09` | PR #5 |
| Paper hypothesis-verification subsection and Appendix | `docs/papers/shielded_qmdp_methods_paper.tex` | `ad1fd48` | PR #6 |
| Reproducibility demonstration script | `scripts/demo_shielded_qmdp.py` + unit tests | `2687669` | PR #7 |
| Model card | `docs/MODEL_CARD.md` | — | PR #8 |
| Paper sole-author refinement | `docs/papers/shielded_qmdp_methods_paper.tex` | — | PR #9 |
| Paper academic-voice refinement | `docs/papers/shielded_qmdp_methods_paper.tex` | `96336e5` | PR #10 |
| **Reference implementation release** | — | **`96336e5`** | **tag `v1.0.0-slice10`** |

## 6. Compliance baseline

Every Shiremoot sub-product is held to a shared six-finding compliance baseline derived from ACCA and CA audit practice. Each Pillar A module in this repository is validated against these findings via `tests/test_compliance_baseline_gates.py`:

1. **Audit trail and reproducibility** — ISA 315/540 + SS1/23 Principle 3 → immutable inference snapshots per material decision, with SHA-256 digest and independent re-digest verification
2. **Conceptual soundness versus over-parameterisation** — SS1/23 Principle 4 → champion–challenger benchmark enforced in the deployment gate
3. **Synthetic-data circularity risk** — generative adversarial networks + IFRS 9 Expected Credit Loss unbiasedness → GAN trajectories restricted to out-of-sample stress testing
4. **Q-MDP myopia in adversarial regimes** → active-sensing persistence detector paired with the shielded policy
5. **Third-party concentration risk** — PRA SS2/21 + CP16/22 → model-agnostic portability, zero hyperscaler lock-in
6. **SMF accountability and segregation of duties** — SM&CR → maker-checker dual authorisation on material commits

See [`docs/research_scope.md`](docs/research_scope.md) §3 for the full baseline specification.

## 7. Installation

### Prerequisites
- Python 3.11 or later
- Git with submodule support
- Access to the PinkMate submodule via git credentials (private)

### Clone with submodule
```bash
git clone --recurse-submodules git@github.com:karansehgal7/shiremoot-finance.git
cd shiremoot-finance
```

If the repository was cloned without `--recurse-submodules`:
```bash
git submodule init
git submodule update
```

### Install
```bash
pip install -e .
pip install -e pinkmate/
```

### Run the test suite
```bash
pytest -v
```

Scaffold-level continuous integration accepts the absence of the optional `imbalanced-learn` and `torch` dependencies; the full empirical evaluation requires both.

## 8. Reference usage

```python
from shiremoot_finance.qmdp_shielded import ShieldedQMDPController
from shiremoot_finance.belief_estimator import CalibratedBeliefEstimator
from shiremoot_finance.regulatory_loader import ModelInventoryLoader

# Load SS1/23-shaped model inventory
loader = ModelInventoryLoader.from_csv("path/to/model_inventory.csv")
records = loader.records

# Train a calibrated belief estimator with champion-challenger verdict
estimator = CalibratedBeliefEstimator.fit(records, seed=42)
assert estimator.champion_challenger_verdict.deploy, (
    "Deployment blocked: champion did not beat challenger by delta_min"
)

# Construct the shielded controller
controller = ShieldedQMDPController(
    belief_estimator=estimator,
    tau_entropy=1.5,      # Shannon-entropy threshold for escalation
    tau_risk=0.08,        # conditional tail-risk threshold for escalation
    smf_holder_id="smf_jane_doe",
)

# Commit a decision with a full audit trail
decision = controller.commit(
    observation=current_observation,
    caller_context={"business_unit": "retail_credit", "requester_id": "op_123"},
)

print(decision.action)              # the committed action, or SHIELDED
print(decision.audit_snapshot)      # immutable inference snapshot with SHA-256 digest
print(decision.override_reason)     # None, or an OverrideReason enum value
```

## 9. Reproducibility

The empirical evaluation reported in the methods paper is reproducible end-to-end from this repository. See [`scripts/README.md`](scripts/README.md) for the empirical runner protocol and [`artifacts/README.md`](artifacts/README.md) for the output artefact schema.

The methods paper's reported empirical tables are anchored at commit SHA `96336e5` (release `v1.0.0-slice10`). Reference run provenance digests:

| Benchmark | SHA-256 prefix | Reference artefact |
|---|---|---|
| Taiwanese BUSN9860 (Kaggle) | `31a04334cd4c…` | `artifacts/empirical_results_busn9860.json` |
| Polish Companies Bankruptcy (UCI #365) | `a39d60f5a9f5…` | `artifacts/empirical_results_polish.json` |

Both runs were seeded at 42 and executed with 1,000 bootstrap replicates.

## 10. Research programme context

Shiremoot Finance is the first implementation artefact of a research programme whose sub-products are developed in separate repositories under a shared four-pillar architecture. Each sub-product is an independent research contribution; the parent brand carries the common institutional-governance lineage.

| Sub-product | Repository | Scope | Regulatory anchor |
|---|---|---|---|
| **Shiremoot Finance** *(this repository)* | `shiremoot-finance` | Pillar A — shielded Q-MDP policy control, four-layer gate, falsifiable hypothesis tests | SS1/23 |
| Shiremoot Regulatory | `shiremoot-regulatory` | Pillar B — Memory-as-a-Model distillation and deduplicated retrieval with GRPO verifiable reasoning over PRA/FCA/EBA/BoE corpora | Regulatory corpus retrieval |
| Shiremoot Fairness | `shiremoot-fairness` | Pillar C.1 — AIF360-grade fairness audit and challenger-champion out-of-time validation | EU AI Act Art. 10 + FCA Consumer Duty |
| Shiremoot Stress | `shiremoot-stress` | Pillar C.2 — conditional WGAN-GP synthetic stress-testing on UK tail regimes | SS1/23 Principle 4 |
| Shiremoot Cyber | `shiremoot-cyber` | CP16/22 operational resilience with sovereign open-weight model distillation | CP16/22 + SS2/21 |
| Shiremoot Treasury | `shiremoot-treasury` | Pillar D — FRN-mapped constrained liquidity optimisation with ACCA treasury governance | FSCS + ISA 315/540 |
| Shiremoot Forecasting | `shiremoot-forecasting` | Tiered time-series governance — ARIMA/SARIMA white-box champions, Prophet operational layer, LSTM guardrailed challenger | SS1/23 Principles 2, 3, 4 (time-series governance) |
| Shiremoot Advisory | `shiremoot-advisory` | BoE / PRA / FCA regulatory consulting engagement framework consuming the above sub-products as reference implementations | Multi-regime advisory surface |

The forward programme and its publication ladder are detailed in [`docs/research_roadmap.md`](docs/research_roadmap.md).

## 11. Research anchors

- **Sehgal, K., 2026.** *A Shielded Q-MDP Controller with Verifiable Audit Invariants for Partially Observable Decision Systems under PRA SS1/23*. arXiv preprint (announcement pending). Reference implementation: this repository, release `v1.0.0-slice10`.
- **Sehgal, K. and Bhatti, K.N., 2026.** IEEE Cyber-AI 2026 paper (Submission #4554; accepted 18 June 2026) — Q-MDP framework for superposition-aware state orchestration.
- **Sehgal, K., 2026.** *Comparative Evaluation of Machine Learning Approaches for Minority-Class Financial Distress Prediction*. arXiv:2605.14067 — the imbalance-aware ML research lineage on which the SMOTE-balanced stacked ensemble champion rests.
- **Sehgal, K., 2026.** *Auditable Climate Risk Intelligence from Fragmented ESG Data*. arXiv:2606.02604 — deterministic orchestration and imbalance-aware learning for Scope 1–3 validation; anchor for the Shiremoot Climate programme.
- **Littman, M.L., Cassandra, A.R., and Kaelbling, L.P., 1995.** Learning policies for partially observable environments: scaling up. *Proceedings of the Twelfth International Conference on Machine Learning* (ICML 1995), 362–370.
- Bank of England and Prudential Regulation Authority supervisory corpus: SS1/23, SS2/21, FS2/24, CP16/22, DP5/22, FS2/23, Financial Stability Report (November 2026), Artificial Intelligence in UK Financial Services (2026).

## 12. Contributing

External contributions to the `shiremoot_finance/` core modules are not accepted. This repository is sole-independent-contribution research evidence. Contributions to tests, documentation, and scripts may be accepted at the discretion of the maintainer under a signed Contributor Licence Agreement.

## 13. Citation

BibTeX entry — to be updated with the arXiv preprint identifier once announced:

```bibtex
@article{sehgal2026shielded,
  title   = {A Shielded {Q-MDP} Controller with Verifiable Audit Invariants
             for Partially Observable Decision Systems under {PRA} {SS1/23}},
  author  = {Sehgal, Karan},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {Reference implementation at
             https://github.com/karansehgal7/shiremoot-finance,
             release v1.0.0-slice10 (commit 96336e5)}
}
```

## 14. Acknowledgements

The author thanks Mr Khawar Naveed Bhatti (Kent Business School, University of Kent) for supervising the MSc dissertation (2023) from which the Taiwanese BUSN9860 empirical anchor is drawn. The author also thanks the maintainers of MAPIE, imbalanced-learn, scikit-learn, and PyTorch, whose work the reference implementation depends on. Any error in the interpretation of SS1/23, FS2/24, or related supervisory statements is the author's own.

## 15. Contact

For commercial licensing, evaluation access under non-disclosure agreement, or regulatory consulting engagements:

**Karan Sehgal** — Canterbury, Kent, United Kingdom
Correspondence: `K.Sehgal@kent.ac.uk`

---

*The shire-moot preserved an eleventh-century institutional logic: that a decision of regional consequence must be made in the presence of a named supervisor, with a record that another body could later re-examine. Eleven centuries on, the same logic is what PRA SS1/23 asks of agentic artificial intelligence in regulated finance.*
