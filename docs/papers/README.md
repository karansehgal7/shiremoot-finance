# Shielded Q-MDP — Methods Paper (IEEE Conference draft)

**Title:** Shielded Q-MDP: Uncertainty-Gated Handback with Tamper-Evident Audit Trails for Agentic AI under PRA SS1/23
**Authors:** Karan Sehgal; Khawar Naveed Bhatti
**Template:** IEEE Conference (IEEEtran, `conference` option)
**Target venues (in order):**
1. IEEE IJCNN (International Joint Conference on Neural Networks)
2. IEEE TNNLS (Transactions on Neural Networks and Learning Systems) — journal-length extension
3. IEEE TAI (Transactions on Artificial Intelligence)
4. NeurIPS / ICML / ICLR (Ethics/Policy/Safety tracks)

## Files

| File | Purpose |
|------|---------|
| `shielded_qmdp_methods_paper.tex` | Main LaTeX source (IEEE conference template, ~9 pages at target length) |
| `shielded_qmdp_methods_paper.bib` | BibTeX references (PRA SS1/23, FS2/24, CP16/22, Littman et al., SMOTE, MAPIE, PyTorch, BUSN9860 dissertation) |
| `README.md` | This file |

## Build

```bash
# Local
pdflatex shielded_qmdp_methods_paper.tex
bibtex   shielded_qmdp_methods_paper
pdflatex shielded_qmdp_methods_paper.tex
pdflatex shielded_qmdp_methods_paper.tex

# Overleaf
#   Upload the .tex + .bib, select "pdfLaTeX" + "BibTeX" compiler.
```

## Planned figures (not yet drawn)

1. **Figure 1 — Four-layer gate flowchart:** QMDP argmax → Layer 1 (point-score) → Layer 2 (conformal lower bound) → Layer 3 (Shannon-entropy handback) → Layer 4 (tail-risk floor) → COMMIT / HANDBACK.
2. **Figure 2 — AuditSnapshot architecture:** ShieldedQMDPController → AuditSnapshot + SHA-256 digest → append-only override history.
3. **Figure 3 — Shiremoot Finance product family roadmap:** Pillar A (agentic control) → Pillar B (data) → Pillar C (regulatory loader) → Pillar D (supervisory override), with Slice 8 Commits 1–8 mapped onto the pillars.

TikZ sources for all three will be added in the next pass.

## Status

- Draft: Methods section complete; empirical evaluation and
  camera-ready figures pending.
- Citations: `conformal_credit` is a placeholder — replace with the
  specific arXiv reference at camera-ready.
- Reproducibility: Shiremoot Finance Commits 1–4 on GitHub
  (https://github.com/karansehgal7/shiremoot-finance), PinkMate
  submodule pinned at `91b1da1`.
