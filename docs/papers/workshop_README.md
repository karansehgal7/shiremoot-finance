# Shielded Q-MDP — Workshop companion (NeurIPS Safe ML format)

**Title:** *Shielded Q-MDP: Uncertainty-Gated Handback for Agentic AI under PRA SS1/23 — A Workshop Companion*
**Target venue:** NeurIPS Safe ML Workshop (4-page limit)
**Submission target:** 2–3 weeks from Slice 9 start

## Files

| File | Purpose |
|---|---|
| `shielded_qmdp_workshop.tex` | Workshop-length paper (4 pages) |
| `shielded_qmdp_methods_paper.bib` | Shared bib with the IJCNN methods paper |
| `workshop_README.md` | This file |

## Relationship to the methods paper

The workshop companion compresses `shielded_qmdp_methods_paper.tex`:

- Related Work → dropped (referenced in methods paper)
- Abstract + Introduction → trimmed to 1 page
- Shielded Q-MDP formal (§3) → KEPT (core contribution)
- Regulatory Conformal Gate (§4) → KEPT
- Audit Architecture (§5) → KEPT
- Implementation (§6) → compressed to a single Reproducibility paragraph
- Discussion → trimmed to 1 paragraph

Results section placeholder — populated once Commit 5 bootstrap-CI numbers
on the synthetic benchmark land.

## Build

NeurIPS workshop style file is placeholder — swap for the real
`neurips_2026_workshop.sty` once downloaded from the official CFP page.

```bash
pdflatex shielded_qmdp_workshop.tex
bibtex   shielded_qmdp_workshop
pdflatex shielded_qmdp_workshop.tex
pdflatex shielded_qmdp_workshop.tex
```
