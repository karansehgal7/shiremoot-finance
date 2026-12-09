---
license: other
license_name: proprietary
license_link: https://github.com/karansehgal7/shiremoot-finance/blob/main/LICENSE
tags:
  - shielded-q-mdp
  - partially-observable-decision-systems
  - uncertainty-quantification
  - conformal-prediction
  - audit-trail
  - regulatory-ml
  - pra-ss1-23
  - model-risk-management
  - financial-distress-prediction
datasets:
  - fedesoriano/company-bankruptcy-prediction
  - polish-bankruptcy
language:
  - en
pipeline_tag: tabular-classification
---

# A Shielded Q-MDP Controller with Verifiable Audit Invariants for Partially Observable Decision Systems under PRA SS1/23

**Author:** Karan Sehgal
**Affiliation:** Kent Business School, University of Kent, Canterbury, Kent, United Kingdom
**Contact:** K.Sehgal@kent.ac.uk
**Code:** https://github.com/karansehgal7/shiremoot-finance
**Methods paper:** `docs/papers/shielded_qmdp_methods_paper.tex` (in preparation for IEEE IJCNN 2027; arXiv v1 dispatched 9 December 2026 (submission submit/8499624); paper identifier pending moderation announcement)

---

## Model summary

A runtime controller for agentic machine-learning systems deployed in regulated UK banking under the Prudential Regulation Authority's Supervisory Statement SS1/23 on model risk management. The controller enforces the four SS1/23 principles (named accountability, tiered proportionality, challenger competition, conservatism-in-use) as **runtime invariants** rather than post-hoc governance paperwork.

Every commit action is gated through a four-layer uncertainty check:

1. **Layer 1 — Conformal point-score rule** (`ŷ ≥ θ_t`)
2. **Layer 2 — Conformal lower-bound rule** (`L̂ ≥ θ_t`; strictly stricter than Layer 1)
3. **Layer 3 — Shannon-entropy handback** when belief dispersion exceeds a tier-aware cap
4. **Layer 4 — Tail-risk quantile floor** on action-specific loss

Any layer failure routes control to a named Senior Manager Function (SMF) holder with the first-failing-layer label persisted in a tamper-evident `AuditSnapshot` carrying a SHA-256 digest.

Tier-aware operating thresholds (θ_t):

| Risk tier | θ_t | Parsimony width cap |
|---|---|---|
| CRITICAL (ICAAP, credit limits) | 0.85 | 0.15 |
| MATERIAL (secured scorecards) | 0.75 | 0.25 |
| MODERATE (challenger, MI) | 0.65 | 0.35 |
| IMMATERIAL (internal productivity) | 0.50 | 0.50 |

---

## Intended use

- Regulated UK banking and adjacent financial-services deployments where SS1/23, SS2/21, FS2/24, or CP16/22 apply
- Reference architecture for firms building agentic ML into prudentially regulated decision paths
- Academic and reviewer-side verification of the "shield fires where it should" claim via the committed H1-H6 test suite

## Not intended for

- Direct consumer-facing credit or benefits decisions without a named SMF holder reviewing handbacks
- Jurisdictions where tier-aware thresholds (0.85 / 0.75 / 0.65 / 0.50) are not the regulator-mandated operating point
- As a replacement for SMF review or audit obligations under SM&CR

---

## Training data

Two public bankruptcy benchmarks with explicit regime-split drift:

- **Taiwanese BUSN9860** ([fedesoriano/company-bankruptcy-prediction](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction)): 6,819 companies × 95 financial-ratio features, 3.23% positive rate. Split into three equal-count temporal regimes (`pre_stress`, `stress`, `post_stress`) exposing between-regime positive-rate drift from 6.15% down to 1.54%.
- **Polish Companies Bankruptcy** ([UCI #365](https://archive.ics.uci.edu/dataset/365)): 43,405 observations × 64 features, 4.82% positive rate. Natural 5-horizon panel (`year_1` through `year_5`); each horizon is its own regime.

Champion: a SMOTE-balanced stacked ensemble (bagging + AdaBoost + gradient boosting), 60% within-regime training split.
Challenger: a three-layer multilayer perceptron trained with Adam and binary cross-entropy under early stopping, no class-weighting (deliberately asymmetric per SS1/23 Principle 3 challenger-independence requirement).

---

## Evaluation

Per-regime verdicts dispatched by 1,000-replicate percentile bootstrap of (challenger F1 − champion F1). Seed 42 throughout.

### BUSN9860 — the shield fires where it should

All three regimes resolve to **INCONCLUSIVE** under the SS1/23-mandated conservative operating threshold of 0.5. The shielded controller refuses to commit. This is not a performance failure; it is the invariant behaviour the architecture is designed to produce under 3.23% aggregate positive rate. A system reporting ~97% accuracy by predicting the majority class everywhere would be the exact default-mode SS1/23 was drafted to prevent.

### Polish — verdict distribution tracks operating difficulty

4 of 5 horizons resolve to **CHAMPION_WINS** on a CI-defensible margin (CI upper strictly below zero). The exception is `year_3`, a documented hard regime where both models collapse to F1 = 0 and the verdict falls to **INCONCLUSIVE**. The architecture correctly flags it.

### Falsifiable hypothesis verification

Six hypotheses (H1, H1', H3, H4, H5, H6) are formally verified against the committed per-regime verdicts in the public integration test suite at the reference commit anchor `02c7d09`. 35 tests passing. The hypothesis-to-rule mapping is tabulated in Appendix A of the methods paper.

---

## How to reproduce

One command:

```bash
git clone https://github.com/karansehgal7/shiremoot-finance.git
cd shiremoot-finance
pip install -e .
python scripts/demo_shielded_qmdp.py --reference-only
```

Expected final line: *"All H1-H6 verdicts match the paper's published findings. The shield fires where it should."*

For the full empirical pipeline, see `scripts/run_empirical.py` (requires BUSN9860 CSV at `data/busn9860.csv` and consolidated Polish CSV at `data/polish_bankruptcy.csv`).

Run digests from the published evaluation: `31a04334cd4c...` (BUSN9860) and `a39d60f5a9f5...` (Polish), both seeded at 42, 1,000 bootstrap replicates.

---

## Honest limitations

- The exchangeability assumption behind the conformal wrapper is empirically false between regimes (positive rates drift 6.15% → 1.54% on BUSN9860; 3.84% → 6.94% on Polish). The regime-level architecture is designed to expose this, not hide it; a drift-adaptive conformal variant is planned.
- The challenger is asymmetric to the champion (no SMOTE preprocessing); this is intentional per SS1/23 Principle 3 but limits direct comparison.
- Threshold sensitivity at 0.5 is deliberate — lowering it would itself be a model change requiring a named SMF holder with an audit note. A threshold-sensitivity sweep is on the roadmap for the journal-length extension.
- The parsimony-flag firing rate in the current empirical runner is a lightweight heuristic; replacing it with the full per-sample regulatory conformal gate is planned future work.
- This is NOT regulatory approval from the PRA. It is a reference architecture; firms using it in production remain responsible for their own SS1/23 compliance.

---

## Citation

```bibtex
@misc{sehgal2026shielded,
  author = {Sehgal, Karan},
  title  = {A Shielded {Q}-{MDP} Controller with Verifiable Audit Invariants for Partially Observable Decision Systems under {PRA} {SS1}/23},
  year   = {2026},
  note   = {Methods paper in preparation for IEEE IJCNN 2027; arXiv v1 dispatched 9 December 2026 (submission submit/8499624); paper identifier pending moderation announcement},
  url    = {https://github.com/karansehgal7/shiremoot-finance}
}
```

Reference commit anchor for the empirical results and H1-H6 test suite: `02c7d09`.

---

## License

Proprietary. © Karan Sehgal 2026. All rights reserved. Patent pending; UK IPO filing reserved. See the repository `LICENSE` for the full text.

## Acknowledgements

The author thanks Mr Khawar Naveed Bhatti (Kent Business School, University of Kent) for supervising the MSc dissertation (2023) from which the empirical anchor on the Taiwanese BUSN9860 dataset is drawn.

The author also thanks the maintainers of [MAPIE](https://github.com/scikit-learn-contrib/MAPIE), [imbalanced-learn](https://imbalanced-learn.org/), and [PyTorch](https://pytorch.org/), whose work the reference implementation depends on. Any error of interpretation of SS1/23 or FS2/24 is the author's own.
