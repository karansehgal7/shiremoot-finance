# A Falsifiable Hypothesis Suite with Paired-Bootstrap Verdicts for Integration-Level PRA SS1/23 Model Risk Compliance Testing

**Author**: Karan Sehgal (sole-authored, Kent Business School alumnus, K.Sehgal@kent.ac.uk)
**Repository**: shiremoot-finance
**Reference implementation commit**: `02c7d09` (PR #5, 11 December 2026)
**Date drafted**: 14 December 2026
**Draft status**: Drafts 1-4 complete — full 10-section paper draft ready for Overleaf import and reviewer-pass

## Files

| File | Contents |
|---|---|
| `falsifiable_hypothesis_suite.tex` | Full IEEE conference template paper draft (~1,700 lines of LaTeX). All 10 sections drafted: Introduction, Background, Related Work, Hypothesis Suite Design (H1-H6 formal specs), Statistical Semantics, Reference Implementation, Cross-Jurisdictional Evaluation, Discussion, Threats to Validity, Conclusion. Two appendices: commit hash and bootstrap sensitivity table. |
| `falsifiable_hypothesis_suite.bib` | BibTeX file with 20+ citations: PRA SS1/23, ISA 315/540, SM&CR, SR 11-7, TRIM, FEAT, Popper, Efron-Tibshirani bootstrap, Altman Z-score, Taiwanese bankruptcy dataset, Polish UCI dataset, SMOTE, Christoffersen backtesting, Danielsson risk modelling, Kiritsis credit-risk validation, Bhatt explainable ML, Zhang ML testing survey, Barr oracle problem, Heinecke GDPR, Peng reproducibility, sibling Shielded Q-MDP paper. |
| `README_hypothesis_suite.md` | This file — build instructions, venue ladder, review checklist. |

## Build

```bash
# From docs/papers/ directory:
pdflatex falsifiable_hypothesis_suite.tex
bibtex falsifiable_hypothesis_suite
pdflatex falsifiable_hypothesis_suite.tex
pdflatex falsifiable_hypothesis_suite.tex
```

Or import into Overleaf:
1. Create new project → Upload Project
2. Upload the three files
3. Set main document to `falsifiable_hypothesis_suite.tex`
4. Overleaf will auto-run the bibtex + pdflatex cycle on first compile

## Target venue ladder

**Primary journal targets**:
1. **IEEE Transactions on Software Engineering (TSE)** — journal, strong fit for executable-compliance methodology. Rolling submission.
2. **IEEE Transactions on Artificial Intelligence (TAI)** — short paper variant for faster acceptance ahead of full journal extension.

**Primary conference targets**:
3. **ACM FAccT 2027** — if fairness/accountability angle foregrounded. Verify deadline via web search before locking (typically late September for January conference).
4. **FSE 2027 Industry Track** — reproducibility-focused venue. Verify deadline via web search.

**Secondary / fallback**:
5. arXiv preprint first (standard move)
6. IEEE IJCNN 2027 short paper variant
7. Journal of Systems and Software

## Pre-submission checklist

- [ ] Verify PRA SS1/23 citation URL still live (Bank of England site)
- [ ] Verify ISA 315/540 citations against current IAASB handbook edition
- [ ] Re-verify Qwen, SMOTE, and other technical citations against current papers
- [ ] Add arXiv preprint ID to sibling Q-MDP paper citation once Q-MDP arXiv is live
- [ ] Verify commit hash `02c7d09` is still the reference-implementation head (re-check against shiremoot-finance main branch at submission time)
- [ ] Run `pdflatex` locally and check for undefined references
- [ ] Spell-check with British English dictionary (paper is British English throughout)
- [ ] Verify Table I verdict figures match the latest reference snapshot digests
- [ ] Verify Table II bootstrap sensitivity figures reproducible from the shipped code

## Known gaps to fill in Draft 5 (post-review pass)

None critical for drafts 1-4. The paper is at reviewer-pass maturity.

Minor polish items for Draft 5:
- Figure 1 (optional): a diagram of the hypothesis suite → principle mapping (currently expressed as prose only)
- Figure 2 (optional): a sample reproducibility manifest JSON structure (currently referenced in prose only)
- Expand Section VIII.1 (cross-pillar invariant) once Royal Society framing is shared

## Cross-pillar invariant hook

Section VIII.1 (Discussion) explicitly invokes the cross-pillar information-preservation invariant that connects this paper to the sibling Shielded Q-MDP paper. This invariant is intended as the theoretical scaffold for the planned Shiremoot programme-level synthesis paper, which will consolidate the information-preservation framing across all sub-products (Finance, Regulatory, and future Fairness, Stress, Cyber, Treasury, Forecasting, Advisory).

## Authorship

Sole-authored. Kent Business School alumnus. K.Sehgal@kent.ac.uk.

No supervisor contribution to the methodology or implementation; the paper's content derives from PRA SS1/23 principles plus the W4 reference implementation shipped at SHA `02c7d09`.

## Licensing

Paper text: proprietary, pending publication at venue above.
Reference implementation: proprietary licence with patent-pending status, per shiremoot-finance LICENSE + NOTICE.md + PATENTS.md pattern.
