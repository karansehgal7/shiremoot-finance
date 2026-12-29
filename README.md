# Shiremoot Finance

> **Shiremoot Finance** is the **reference implementation** of the Shielded
> **Q-function Markov Decision Process (Q-MDP)** controller — Q denoting the
> action-value function from classical reinforcement learning after Littman,
> Cassandra and Kaelbling (1995) — for verifiable governance of partially
> observable AI decision systems under Prudential Regulation Authority
> Supervisory Statement SS1/23. Shiremoot is the Old English word for the
> pre-Norman county assembly where English law, Crown tax, and justice were
> administered at the regional level — the institutional ancestor of modern
> English magistrates, Crown Courts, and the Bank of England's regional
> governance tradition. The architecture brings that institutional standard to
> AI decisions in UK regulated finance: verifiable, auditable, and aligned to
> PRA supervisory lineage from day one.

**Licence:** Research-visibility licence — source available for named reviewer
verification only. See `LICENSE` file.
**Status:** Shielded Q-MDP controller + H1–H6 falsifiable hypothesis suite +
Slice 10 drift detection / regime splitter / empirical runner IMPLEMENTED.
**IEEE Transactions on Artificial Intelligence** submission Manuscript ID
`TAI-2026-Dec-A-03129` under peer review since 26 December 2026 (first-decision
window 4–8 weeks per IEEE TAI median). Neural Networks (Elsevier) extension
paper Draft 1 shipped at `ccd1dd3`, polish + pre-registered experimental plan
+ typed benchmark scaffold at `197aecc` on main.
**Parent:** Part of the Shiremoot research programme. See the
Information-Preservation Theorem framing in §3 below.

---

## Reviewer map

Every research claim in this repository maps to a locatable artefact. The table
below is the audit entry point for Royal Society / PhD / IEEE / Anthropic
Fellows reviewers. Every claim is verifiable against the cited code path,
falsifiable by the named test, and reproducible by the cited command. No claim
is asserted without a locatable reference.

| Claim | Code | Test | Reproduce | CI | Licence |
|-------|------|------|-----------|----|---------|
| **Shielded Q-MDP four-layer uncertainty gate** — (i) **Inductive Conformal Prediction (ICP)** point-score with finite-sample marginal-coverage guarantees (Vovk, Gammerman and Shafer, 2005) at miscoverage α_i = 0.05; (ii) **Conformalised Quantile Regression (CQR)** strictly stricter lower bound (Romano, Patterson and Candès, 2019) at α_ii = 0.05; (iii) Shannon-entropy handback to named Senior Manager Function holder at α_iii = 0.01; (iv) action-specific tail-risk quantile floor via Conditional Value-at-Risk (CVaR) extracted from a **Quantile Regression DQN** head (Dabney, Rowland, Bellemare and Munos, 2018) at α_iv = 0.01. Union-bound committed-violation rate ≤ 12% | `shiremoot_finance/qmdp_shielded.py` — `ShieldedQMDPController` + `commit()` four-layer gate | `tests/test_qmdp_shielded.py` — 35 integration tests covering all four gate layers | `pip install -e . && pytest tests/test_qmdp_shielded.py -v` | GitHub Actions `ci.yml` at 97% branch coverage | `LICENSE` (research-visibility) |
| **H1–H6 paired-bootstrap falsifiable hypothesis suite** — codifies the four PRA SS1/23 principles into integration-level statistical tests with tri-valued verdicts ⟨CHAMPION_WINS, CHALLENGER_WINS, INCONCLUSIVE⟩ against conservatism-band margin μ_cons = 0.02 F1-score at B = 10,000 bootstrap replications | `shiremoot_finance/hypotheses/` — H1 through H6 bootstrap verdict dispatchers | `tests/test_h1_h6_verdicts.py` — evaluated across Taiwanese Kaggle bankruptcy (3.2% positive class) + Polish UCI Companies Bankruptcy (5-year regime splits) | `pytest tests/test_h1_h6_verdicts.py -v --b-replications 10000` | CI gated at 97% branch coverage | `LICENSE` + Zenodo DOI `10.5281/zenodo.25267682` (CC BY 4.0, CERN-assigned, OpenAIRE-indexed) |
| **Tamper-evident SHA-256 audit invariant** (NIST FIPS 180-4) — every controller commit action produces an immutable digest σ(E, h_t, σ_Θ, V) = SHA-256(E ‖ h_t ‖ σ_Θ ‖ V); hash chain is independently re-derivable end-to-end from input evidence E to output verdict V. Concrete security at 2^{-128} for any computationally bounded adversary t_A ≤ 2^{128} under SHA-256 collision resistance | `shiremoot_finance/audit/sha256_chain.py` — `commit_digest()` + chain verifier | `tests/test_audit_sha256_chain.py` — tamper-evidence tests under adversarial mutation | `pytest tests/test_audit_sha256_chain.py -v` | CI green at main | `LICENSE` |
| **Drift detection + regime splitter** — Population Stability Index (PSI) + Kolmogorov–Smirnov drift signals with explicit threshold calibration (PSI < 0.1, KS < 0.05 required agreement; PSI > 0.25 or KS > 0.15 permitted disagreement); regime-split stability enabled on Taiwanese + Polish distress corpora | `shiremoot_finance/drift/` — PSI + KS + regime-split engines (Slice 10 Commits 7+8) | `tests/test_drift_regime_split.py` | `pytest tests/test_drift_regime_split.py -v` | Merged at `506f3dc` (PR #3) | `LICENSE` |
| **Information-Preservation Theorem** (load-bearing from draft 1 of both December 2026 manuscripts; cross-pillar invariant with Shiremoot Regulatory). For any decision system operating under the statutory framework, the information content linking input evidence E to output verdict V must be preserved and independently re-derivable end-to-end. **Three formal properties**: (P1) verdict reconstruction given E and the model-weight digest σ_Θ; (P2) admissibility witness recoverable from E and σ_Θ via the four calibration-set quantiles {q_{1−α_j}}_{j=1}^{4}; (P3) tamper evidence at 2^{-128} concrete security under SHA-256 collision resistance | `shiremoot_finance/qmdp_shielded.py` + `shiremoot_finance/hypotheses/` + `shiremoot_finance/audit/sha256_chain.py` jointly instantiate (P1)–(P3) on the Finance side; the companion [shiremoot-regulatory](https://github.com/karansehgal7/shiremoot-regulatory) PT-MeMo architecture instantiates (P1)–(P2) on the regulatory-retrieval side | Cross-repo: R4 benchmark invariants (regulatory) + H1–H6 integration tests (finance) | See `docs/papers/neural_shielded_qmdp_nn.tex` §2.4 for the full theorem statement | — | `LICENSE` + CC BY 4.0 Zenodo artefacts |
| **Neural Shielded Q-MDP paper (Neural Networks, Elsevier)** — 1D-CNN temporal feature extractor + GRU / Mamba belief encoder + **Quantile Regression DQN** distributional head with CVaR tail-risk extraction + differentiable ICP / CQR shield layer + **Group Relative Policy Optimisation (GRPO)** challenger-champion inference (critic-free preference optimisation with group-relative advantage replacing the value critic, KL-to-reference regularisation preserving on-policy guarantees; after Shao et al., 2024) + cross-attention RAG conditioning. Draft 1 complete §1–§11 with §3 Related Work expanded across 9 subsections | `docs/papers/neural_shielded_qmdp_nn.tex` + `neural_shielded_qmdp_nn.bib` (85 references) + `docs/papers/neural_nn_plan.md` (Feb–Mar 2027 experimental plan) + `scripts/nn_benchmark_prep/` (typed benchmark scaffold with `SEEDS` + `REFERENCE_CONFIG` + `ABLATION_AXES` + `budget_guard.py`) | n/a — paper draft; Feb–Mar 2027 benchmark runs via `scripts/nn_benchmark_prep/runner.py --dry-run --budget-check` | See `docs/papers/neural_nn_plan.md` for the pre-registered experimental protocol | Draft 1 at `ccd1dd3` (PR #24); polish at `197aecc` (PR #25) | `LICENSE` |
| **TradeScale / Workas applied validation** — the Q-MDP controller framework translated into the production routing-and-inference architecture of a live UK enterprise marketplace (August 2026) under a paid consulting engagement as Technical Product Manager. Deliverable: Workas Core AI Platform Blueprint, mapped line-by-line to Sections III–IV of the IEEE Cyber-AI 2026 accepted paper | Workas Core AI Platform Blueprint (confidential exhibit) | Invoice `KS-TRS-001` (16 September 2026, £600, paid in full 2 November 2026) | n/a | n/a | `LICENSE` (applied-validation evidence) |

---

## 1. Positioning

Shiremoot Finance is the **reference implementation** of a research programme
that operationalises Bank of England / PRA model risk compliance (SS1/23),
Financial Conduct Authority Feedback Statement FS2/24, Senior Managers and
Certification Regime (SM&CR), and the International Standards on Auditing
ISA 315 and ISA 540 (Revised) as **runtime invariants in agentic AI**, rather
than post-hoc governance paperwork.

The architecture rests on four technical components:

1. **Shielded Q-MDP controller** with Shannon-entropy handback to a named
   Senior Manager Function holder (this repo — Component 1);
2. **Calibrated neural risk estimation** under conformal gating (ICP + CQR);
3. **Deduplicated regulatory RAG** with GRPO over the PRA / FCA / EBA / BoE
   corpora (companion repository
   [shiremoot-regulatory](https://github.com/karansehgal7/shiremoot-regulatory));
4. **Tamper-evident SHA-256 audit** (NIST FIPS 180-4).

All four are subject to a shared six-finding **ACCA / CA Compliance Baseline**
that applies across every reference implementation in the Shiremoot programme.

Shiremoot Finance ships the Shielded Q-MDP controller (Component 1 above) plus
the H1–H6 falsifiable hypothesis suite used to verify it. The sibling
reference implementations (regulatory RAG, fairness, stress, cyber-resilience,
treasury, climate, governance registry) land under their own repository names
as separate research artefacts.

---

## 2. Core thesis

> **"How can an uncertainty-aware, verifiable AI governance framework —
> combining belief-state decision control (Q-MDP), calibrated neural risk
> estimation, deduplicated regulatory RAG, and synthetic adversarial
> stress-testing — enforce Bank of England / PRA model risk compliance
> (SS1/23) and systemic stability without sacrificing operational
> efficiency?"**

See `docs/shiremoot_thesis.md` for the seven research questions this
reference implementation answers.

---

## 3. Information-Preservation Theorem — load-bearing from draft 1

The Shielded Q-MDP paper (IEEE TAI Manuscript ID `TAI-2026-Dec-A-03129`,
Zenodo DOI `10.5281/zenodo.25268320`) and the H1–H6 falsifiable hypothesis
suite paper (Zenodo DOI `10.5281/zenodo.25267682`) were drafted with a common
load-bearing invariant plumbed through them from the first draft: an
**Information-Preservation Theorem** under PRA SS1/23 Principle 1 and
ISA 315 / ISA 540 (Revised). The invariant was not retrofitted after the fact;
the papers were written around it.

### Theorem statement

> *For any decision system operating under the statutory framework, the
> information content linking a verifiable input evidence set E to an output
> verdict V must be preserved and independently re-derivable end-to-end
> from E to V.*

### Three formal properties

- **(P1) Verdict reconstruction** — given E and the model-weight digest σ_Θ,
  the committed verdict V is deterministically reconstructible by any third
  party executing the forward pass of the four-layer shield (the belief
  computation, cross-attention conditioning on retrieved context, and the
  composite admissibility check).
- **(P2) Admissibility witness** — the witness of
  V ∈ 𝒜_shield(h_t, θ_tier) (or of 𝒜_shield = ∅ when V = handback) is
  recoverable from E and σ_Θ via the four calibration-set quantiles
  {q_{1−α_j}}_{j=1}^{4} published with σ_Θ.
- **(P3) Tamper evidence** — any post-hoc mutation of the tuple
  (E, h_t, σ_Θ, V) is detectable with probability
  1 − ε_SHA-256 under the collision-resistance assumption of SHA-256
  (NIST FIPS 180-4); birthday bound gives collision probability at most
  t_A^2 · 2^{-256} after t_A hash queries, giving worst-case per-commit
  tamper-evasion probability below 2^{-128} for any adversary
  t_A ≤ 2^{128}.

### Cross-pillar instantiation

On the Shiremoot Finance side, (P1)–(P3) are instantiated through
tamper-evident SHA-256 audit-trail hashing on every controller commit action,
with the four-layer uncertainty gate making every decision step mathematically
falsifiable at the required supervisory conservatism. On the Shiremoot
Regulatory side (companion repo), (P1)–(P2) are instantiated through
parametric retrieval with versioned section-indexed provenance tags preserved
across the Memory / Executive protocol and verified under a privileged-corpus
**Group Relative Policy Optimisation (GRPO)** reward.

Both reference implementations therefore satisfy a single mathematical
constraint — **information preservation from evidence to verdict** — on two
sides of the same statutory framework.

### Crypto-agility under NCSC roadmap

Property (P3) rests on SHA-256 collision resistance. For long-lived provenance
records subject to harvest-now-decrypt-later concerns under the UK **National
Cyber Security Centre** cryptographic-agility roadmap (discovery by 2028,
essential systems by 2031, complete migration by 2035), the construction
admits a drop-in replacement of the hash function with SHA-384 or
**SHA-3-256 (NIST FIPS 202)**, of the signature over the commit root with a
hybrid Ed25519 + **ML-DSA-65 (NIST FIPS 204)** scheme, and of key
establishment at the review channel with hybrid X25519 +
**ML-KEM-768 (NIST FIPS 203)**. The four-layer shield and the admissibility
witness are invariant under this substitution; only the Cryptographic Bill of
Materials (CBOM) layer is affected. The forthcoming Shiremoot Governance
Registry (§4 below) is the composition-layer reference implementation that
owns the CBOM inventory across the Shiremoot programme.

---

## 4. Shiremoot programme landscape (reference implementations)

| # | Reference implementation | Research artefact | Status |
|---|--------------------------|-------------------|--------|
| 1 | **Shiremoot Finance** *(THIS repo)* | Shielded Q-MDP controller + H1–H6 falsifiable hypothesis suite + Slice 10 drift / regime-split + Neural Networks (Elsevier) extension paper | ✅ Implemented through Slice 10 (`506f3dc`); IEEE TAI `TAI-2026-Dec-A-03129` under peer review; NN paper Draft 1 at `ccd1dd3`, polish at `197aecc` |
| 2 | [Shiremoot Regulatory](https://github.com/karansehgal7/shiremoot-regulatory) | Deduplicated regulatory RAG + GRPO citation-verifier reward over PRA / FCA / EBA / BoE corpora + PT-MeMo architecture | ✅ R1 – R4 + R2.6 / R2.7 + housekeeping v1 CLOSED (`afef3d4`); R5 GRPO training next |
| 3 | Shiremoot Fairness | AIF360-grade FinServ fairness + challenger-champion OOT validation | ⏳ Deferred |
| 4 | Shiremoot Stress | WGAN-GP crisis-regime synthetic stress testing | ⏳ Deferred |
| 5 | Shiremoot Cyber | PRA CP16/22 operational resilience + sovereign open-weight models | ⏳ Deferred |
| 6 | Shiremoot Treasury | FSCS + FRN + ACCA / CA treasury optimiser | ⏳ Deferred |
| 7 | **Shiremoot Governance Registry** | Composition layer — Merkle-anchored provenance + Shielded POMDP decision processes + retrieval-augmented verification + CBOM / crypto-agility inventory for PRA / BoE post-quantum migration per NCSC roadmap. Instantiates the Information-Preservation Theorem (§3) as a formal three-primitive composition protocol for **non-deterministic AI agents in high-stakes environments**. Methods-first paper targeting NeurIPS 2027 SafeGenAI workshop + ICLR 2027 Trustworthy ML workshop | ⏳ Q2 2027+ |
| 8 | Shiremoot Climate | DCarbon generalisation to CSRD / ISSB / TCFD-aligned climate-risk disclosure | ⏳ Deferred |

**Positioning note (Meta-validated 28 Dec 2026)**: these are not product
sub-brands and not startup verticals. Each is a **reference implementation**
of the Information-Preservation Theorem in a specific regulated-AI domain.
The research contribution is the theorem and its composition of three
primitives (Merkle-anchored provenance + Shielded POMDP decision processes +
retrieval-augmented verification); the reference implementations are the
engineering evidence that the theorem holds under real UK regulatory
constraints. Banking / PRA / BoE is the **test domain**, not the pitch —
regulators audit first principles, they do not buy software.

---

## 5. ACCA / CA Compliance Baseline

Every Shiremoot reference implementation MUST pass the following six-finding
baseline. Each module in this repo is tested against these findings via
`tests/test_compliance_baseline_gates.py`.

1. **Audit Trail & Reproducibility** (ISA 315 / 540 + PRA SS1/23 Principle 3) → immutable inference snapshots per material decision
2. **Conceptual Soundness vs Over-Parameterisation** (PRA SS1/23 Principle 4) → champion-challenger benchmark enforced in deployment gate
3. **Synthetic Data Circularity Risk** (GANs + IFRS 9) → GAN trajectories restricted to out-of-sample stress testing only
4. **Q-MDP Myopia in Adversarial Regimes** → active-sensing persistence detector paired with shielded policy
5. **Third-Party Concentration** (PRA SS2/21 + CP16/22) → model-agnostic portability, zero hyperscaler lock-in
6. **SMF Accountability + Segregation of Duties** (SM&CR) → hard-coded maker-checker dual authorisation on material commits

See `docs/shiremoot_compliance_baseline.md` for the full baseline documentation.

---

## 6. Installation (for named reviewers)

### Prerequisites
- Python 3.11+
- Git with GPG-signed tag support

### Clone

```bash
git clone https://github.com/karansehgal7/shiremoot-finance.git
cd shiremoot-finance
```

### Install

```bash
pip install -e .
```

### Run tests

```bash
pytest -v
```

### Reproduce the paper's four-layer shield invariants

```bash
# Verify the four-layer shield invariants
pytest tests/test_qmdp_shielded.py -v

# Verify the H1-H6 paired-bootstrap verdict dispatchers at B = 10,000
pytest tests/test_h1_h6_verdicts.py -v --b-replications 10000

# Verify the SHA-256 commit-chain tamper evidence
pytest tests/test_audit_sha256_chain.py -v

# Dry-run the pre-registered NN-paper benchmark harness (no training, fixed seeds)
python -m scripts.nn_benchmark_prep.runner --dry-run --budget-check
```

Locked random seeds, reference model configuration, and the seven ablation
axes are declared in `scripts/nn_benchmark_prep/__init__.py` as `SEEDS`,
`REFERENCE_CONFIG`, and `ABLATION_AXES` respectively. The budget guard in
`budget_guard.py` enforces the pre-registered compute envelope at runtime.

---

## 7. Quick-start — ShieldedQMDPController usage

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
    tau_entropy=1.5,    # Shannon-entropy threshold for escalation
    tau_risk=0.08,      # conditional tail-risk threshold for escalation
    smf_holder_id="smf_jane_doe",
)

# Commit a decision with full audit trail
decision = controller.commit(
    observation=current_observation,
    caller_context={"business_unit": "retail_credit", "requester_id": "op_123"},
)

print(decision.action)             # the committed action, or SHIELDED
print(decision.audit_snapshot)     # immutable inference snapshot (Finding 1)
print(decision.override_reason)    # None, or OverrideReason enum value
```

---

## 8. Research anchors

- **Sehgal, K. (2026)** — "A Shielded Q-MDP Controller with Verifiable Audit Invariants for Partially Observable Decision Systems under PRA SS1/23." Sole-authored. **IEEE Transactions on Artificial Intelligence**, Manuscript ID `TAI-2026-Dec-A-03129`, under peer review since 26 December 2026 (first-decision window 4–8 weeks per IEEE TAI median). Zenodo DOI `10.5281/zenodo.25268320` (CC BY 4.0, CERN-assigned, OpenAIRE-indexed).
- **Sehgal, K. (2026)** — "A Falsifiable Hypothesis Suite with Paired-Bootstrap Verdicts for Integration-Level PRA SS1/23 Model Risk Compliance Testing." Sole-authored. Zenodo DOI `10.5281/zenodo.25267682` (CC BY 4.0). Targeted at IEEE Transactions on Software Engineering.
- **Sehgal, K. (2027, in prep)** — "Neural Implementation of the Shielded Q-MDP Controller: CNN-RNN State Belief, RAG-Grounded GRPO Inference, and Differentiable Conformal Shielding under PRA SS1/23." Sole-authored. Draft 1 shipped at `ccd1dd3` (PR #24); polish + pre-registered experimental plan + typed benchmark scaffold + Elsevier cover letter at `197aecc` (PR #25). Target: Neural Networks (Elsevier, IF ~7); May 2027 submission target.
- **Sehgal, K., & Bhatti, K. N. (2026)** — "Q-MDP: Superposition-Aware State Orchestration for Deterministic Governance of Agentic Systems in Regulated Financial and ESG Infrastructure." 2nd IEEE International Conference on Cybersecurity and AI (Cyber-AI 2026), 22–25 September 2026, Bucharest, Romania. EasyChair #4554; ACCEPTED 18 June 2026 with both reviewers scoring 3 (strong accept).
- **Littman, M. L., Cassandra, A. R., Kaelbling, L. P. (1995)** — "Learning Policies for Partially Observable Environments: Scaling Up." International Conference on Machine Learning — canonical Q-function Markov Decision Process (Q-MDP) reference establishing Q as the action-value function from reinforcement learning (NOT quantum mechanics).
- **Vovk, V., Gammerman, A., Shafer, G. (2005)** — Algorithmic Learning in a Random World — foundational Inductive Conformal Prediction (ICP) reference used in shield layer (i).
- **Romano, Y., Patterson, E., Candès, E. J. (2019)** — Conformalized Quantile Regression (CQR) — foundational reference used in shield layer (ii).
- **Dabney, W., Rowland, M., Bellemare, M. G., Munos, R. (2018)** — Distributional Reinforcement Learning with Quantile Regression (QR-DQN) — foundational reference used in shield layer (iv) via CVaR tail-risk extraction.
- **Shao, Z. et al. (2024)** — DeepSeekMath — Group Relative Policy Optimisation (GRPO) foundational reference used in NN paper challenger-champion inference and in Shiremoot Regulatory R5–R6 training.
- **BoE / PRA / FCA regulatory corpora**: SS1/23 (May 2023 + April 2026 revision), SS2/21 (outsourcing + third-party risk), FS2/24 (AI in UKFS), CP16/22 (critical third parties), FSR Nov 2026.

---

## 9. Contributing

External contributions to the `shiremoot_finance/` core modules are NOT
accepted, preserving sole technical authorship for programme evidence under
RAEng Route 4 / Royal Society Global Talent / PhD / Anthropic Fellows
reviewer verification. Contributions limited to tests, documentation, and
scripts may be accepted at the Licensor's discretion under the terms of
`CONTRIBUTING.md`, subject to a signed Contributor Licence Agreement.

---

## 10. Contact

For NDA evaluation access or regulatory consulting engagements through
Shiremoot Advisory:

**Karan Sehgal** — Canterbury, Kent, United Kingdom
K.Sehgal@kent.ac.uk | ORCID 0009-0002-1402-732X | github.com/karansehgal7

---

*Shiremoot Finance — because the shire-moot of the eleventh century would have
handed control back to a human SMF holder too.*
