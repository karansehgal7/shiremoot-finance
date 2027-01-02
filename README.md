# Shiremoot Finance

> **Shiremoot Finance** is the governance-orchestrated AI platform for **auditable model risk management in Bank of England–regulated financial services**. Shiremoot is the Old English word for the pre-Norman county assembly where English law, Crown tax, and justice were administered at the regional level — the institutional ancestor of modern English magistrates, Crown Courts, and the BoE's regional governance tradition. We built Shiremoot Finance to bring that same institutional standard to AI decisions in UK regulated finance: verifiable, auditable, and aligned to PRA supervisory lineage from day one.

**License:** Proprietary — source available for named evaluation only. See `LICENSE` file.
**Status:** Lane 2 Slice 8 MVP — Pillar A (QMDP shielded policy) implemented.
**Parent:** Part of the Shiremoot product family. See [Shiremoot Advisory positioning](docs/shiremoot_advisory_positioning.md) for consulting engagement information.

---

## 1. Positioning

Shiremoot Finance aligns to the four core UK regulatory frameworks shaping agentic AI in financial services: **PRA SS1/23** (model risk management), **PRA SS2/21** (operational resilience + third-party risk), **PRA FS2/24** (AI in UK financial services), and **PRA CP16/22** (operational resilience for critical third parties).

The Shiremoot architecture rests on four technical pillars — QMDP-shielded policy control, deduplicated regulatory RAG + verifiable reasoning, neural + GAN adversarial stress testing, and FSCS + ACCA-grade treasury governance — all subject to a shared **six-finding ACCA/CA Compliance Baseline** that applies across every product in the Shiremoot family.

Shiremoot Finance is **Slice 8 Lane 2 MVP** (Pillar A implemented). Sibling products land across the Shiremoot family in subsequent slices.

---

## 2. Core thesis

> **"How can an uncertainty-aware, verifiable AI governance framework — combining belief-state decision control (QMDP), calibrated neural risk estimation, deduplicated regulatory RAG, and synthetic adversarial stress-testing — enforce Bank of England / PRA model risk compliance (SS1/23) and systemic stability without sacrificing operational efficiency?"**

See `docs/shiremoot_thesis.md` for the seven research questions this platform answers.

---

## 3. Four-Pillar Architecture

| Pillar | Scope | Product landing | Status |
|---|---|---|---|
| **Pillar A** — QMDP Control with Shannon-entropy handback | Uncertainty-gated SMF escalation + conditional tail-risk gating | Shiremoot Finance (THIS repo) — **Slice 8 MVP** | ✅ Implemented |
| **Pillar B** — Regulatory RAG + Verifiable Reasoning | Deduplicated hybrid RAG + GRPO over BoE/PRA/FCA/EBA corpora | Shiremoot Regulatory — Slice 8.5 | ⏳ Deferred |
| **Pillar C.1** — Neural + Classical Challenger-Champion + FinServ Fairness | AIF360-grade fairness + challenger-champion OOT validation | Shiremoot Fairness — Slice 9 | ⏳ Deferred |
| **Pillar C.2** — Synthetic Crisis Generalisation | WGAN-GP crisis-regime synthetic stress testing | Shiremoot Stress — Slice 9.5 | ⏳ Deferred |
| **Pillar D** — FSCS + ACCA/CA Treasury Governance | FRN-mapped constrained liquidity optimisation | Shiremoot Treasury — Slice 11 | ⏳ Deferred |
| *Cyber-resilience + CP16/22* | Operational resilience + open-weight local-model distillation | Shiremoot Cyber — Slice 10 | ⏳ Deferred |
| *Consulting services layer* | BoE/PRA/FCA regulatory engagement framework | Shiremoot Advisory — Slice 12 | ⏳ Deferred |

See `docs/architecture.md` for the full architecture detail.

---

## 4. ACCA/CA Compliance Baseline

Every Shiremoot sub-product MUST pass the following six-finding baseline. Each Pillar A module in this repo is tested against these findings via `tests/test_compliance_baseline_gates.py`.

1. **Audit Trail & Reproducibility** (ISA 315/540 + SS1/23 Principle 3) → immutable inference snapshots per material decision
2. **Conceptual Soundness vs Over-Parameterisation** (SS1/23 Principle 4) → champion-challenger benchmark enforced in deployment gate
3. **Synthetic Data Circularity Risk** (GANs + IFRS 9) → GAN trajectories restricted to out-of-sample stress testing only
4. **QMDP Myopia in Adversarial Regimes** → active-sensing persistence detector paired with shielded policy
5. **Third-Party Concentration** (PRA SS2/21 + CP16/22) → model-agnostic portability, zero hyperscaler lock-in
6. **SMF Accountability + Segregation of Duties** (SM&CR) → hard-coded maker-checker dual authorisation on material commits

See `docs/shiremoot_compliance_baseline.md` for the full baseline documentation.

---

## 5. Installation (for named evaluators under NDA)

### Prerequisites
- Python 3.11+
- Git with submodule support
- Access to the PinkMate submodule via git credentials (private)

### Clone with submodule

```bash
git clone --recurse-submodules git@github.com:karansehgal7/shiremoot-finance.git
cd shiremoot-finance
```

If you already cloned without `--recurse-submodules`:

```bash
git submodule init
git submodule update
```

### Install

```bash
pip install -e .
pip install -e pinkmate/
```

### Run tests

```bash
pytest -v
```

---

## 6. Quick-start — ShieldedQMDPController usage

```python
from shiremoot_finance.qmdp_shielded import ShieldedQMDPController
from shiremoot_finance.belief_estimator import CalibratedBeliefEstimator
from shiremoot_finance.regulatory_loader import ModelInventoryLoader

# Load SS1/23-shaped model inventory
loader = ModelInventoryLoader.from_csv("path/to/model_inventory.csv")
records = loader.records

# Train a calibrated belief estimator with champion-challenger verdict
estimator = CalibratedBeliefEstimator.fit(records, seed=20261228)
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

## 7. Research anchors

- **Sehgal & Bhatti 2026** — IEEE Cyber-AI 2026 paper (Submission #4554, accepted 18 June 2026)
- **Shiremoot BoE AI Governance paper** (Sehgal 2027, in prep) — written from the BoE blueprint
- **Littman, M.L., Cassandra, A.R., Kaelbling, L.P. 1995** — Learning Policies for Partially Observable Environments: Scaling Up (ICML 1995) — canonical Q-MDP reference
- BoE/PRA regulatory corpora: SS1/23, SS2/21, FS2/24, CP16/22, FSR Nov 2026, AI in UKFS 2026

---

## 8. Shiremoot product family

| Product | Slice | Scope |
|---|---|---|
| **Shiremoot Finance** | Slice 8 MVP | Pillar A QMDP shielded policy + ACCA baseline (**THIS repo**) |
| Shiremoot Regulatory | Slice 8.5 | Pillar B — MeMo + deduplicated RAG + GRPO over BoE/PRA/FCA/EBA |
| Shiremoot Fairness | Slice 9 | Pillar C.1 — AIF360 FinServ fairness + challenger-champion |
| Shiremoot Stress | Slice 9.5 | Pillar C.2 — WGAN-GP crisis-regime stress testing |
| Shiremoot Cyber | Slice 10 | CP16/22 operational resilience + sovereign open-weight models |
| Shiremoot Treasury | Slice 11 | Pillar D — FSCS + FRN + ACCA treasury optimiser |
| Shiremoot Advisory | Slice 12 | BoE/PRA/FCA consulting services wrapping the full family |

---

## 9. Contributing

External contributions to the `shiremoot_finance/` core modules are NOT accepted. Contributions limited to tests, documentation, and scripts may be accepted at the Licensor's discretion under the terms of `CONTRIBUTING.md`, subject to a signed Contributor Licence Agreement.

---

## 10. Contact

For commercial licensing, NDA evaluation access, or regulatory consulting engagements through Shiremoot Advisory:

**Karan Sehgal** — Canterbury, Kent, United Kingdom
[contact details to be added upon domain + Companies House registration]

---

*Shiremoot Finance — because the shire-moot of the eleventh century would have handed control back to a human SMF holder too.*
