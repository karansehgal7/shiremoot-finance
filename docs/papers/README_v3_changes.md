# Shielded Q-MDP v3 bundle — IEEE TAI template migration

**Target:** IEEE Transactions on Artificial Intelligence (IEEE TAI) short paper submission

**Base:** v2 at shiremoot-finance SHA `e05c068` (PR #18 IEEE Transactions template)

**v3 destination:** PR #19 on shiremoot-finance main

## What changed from v2 → v3

Seven surgical edits to `shielded_qmdp_methods_paper.tex`. No methodological or empirical changes; no `.bib` changes; no figure changes.

### Edit 1 — Documentclass IEEEtran → IEEEtai
```
- \documentclass[journal]{IEEEtran}
+ \documentclass[journal]{IEEEtai}
```
TAI uses a custom class `IEEEtai.cls` (bundled in this zip), NOT standard IEEEtran. IEEE Publishing Portal and ScholarOne format checks reject IEEEtran submissions to TAI.

### Edit 2 — Removed stale IEEEtran-only comment line
```
- % \IEEEoverridecommandlockouts  % conference-only directive; disabled for IEEEtran journal mode (IEEE TAI short paper)
```
No functional change (was already commented). Removed to keep preamble clean.

### Edit 3 — hyperref colorlinks per TAI template
```
- \usepackage{hyperref}
+ \usepackage[colorlinks,urlcolor=blue,linkcolor=blue,citecolor=blue]{hyperref}
```
Matches the TAI template's hyperref options so links render consistently with TAI house style.

### Edit 4 — Added theorem/lemma declarations before `\begin{document}`
```
+ \newtheorem{theorem}{Theorem}
+ \newtheorem{lemma}{Lemma}
```
TAI template prescribes these. Harmless if not used; required for compile compatibility.

### Edit 5 — Author block converted from IEEEauthorblock to IEEEtai thanks-based format
```
- \author{\IEEEauthorblockN{Karan Sehgal}
- \IEEEauthorblockA{\textit{Kent Business School} \\
- \textit{University of Kent}\\
- Canterbury, Kent, United Kingdom \\
- K.Sehgal@kent.ac.uk}
- }
+ \author{Karan Sehgal%
+ \thanks{Manuscript submitted December 2026. This work was conducted independently without external funding.}%
+ \thanks{K. Sehgal is with Kent Business School, University of Kent, Canterbury, Kent CT2 7PE, United Kingdom (e-mail: K.Sehgal@kent.ac.uk).}%
+ \thanks{This paragraph will include the Associate Editor who handled your paper.}}
+
+ \markboth{IEEE Transactions on Artificial Intelligence, Vol.~XX, No.~X, Month~2027}%
+ {Sehgal: A Shielded Q-MDP Controller with Verifiable Audit Invariants under PRA SS1/23}
```
IEEEtai expects the thanks-based author block, not IEEEauthorblockN/A. The `\markboth{...}` adds the journal running head.

### Edit 6 — Removed `\IEEEpeerreviewmaketitle` + added mandatory Impact Statement
```
- \maketitle
- \IEEEpeerreviewmaketitle
-
- \begin{abstract}
+ \maketitle
+
+ \begin{IEEEImpStatement}
+ [~150 word impact statement — see .tex for full text]
+ \end{IEEEImpStatement}
+
+ \begin{abstract}
```
`\IEEEpeerreviewmaketitle` is IEEEtran-specific — IEEEtai doesn't need it. `IEEEImpStatement` is a TAI-specific REQUIRED environment that didn't exist in IEEEtran.

### Edit 7 — Drop-cap at start of Introduction
```
- The Bank of England's Prudential Regulation Authority
+ \IEEEPARstart{T}{he} Bank of England's Prudential Regulation Authority
```
Standard IEEE journal-style opening. Letter `T` because the intro starts with "The".

## Unchanged from v2

- Abstract body (~300 words, SS1/23 principles + four-layer gate description)
- Keywords list
- All of §II Related Work, §III Shielded Q-MDP formal, §IV Regulatory Conformal Gate, §V Audit Architecture, §VI Implementation, §VII Discussion
- Appendix A (H1-H6 hypothesis-to-rule mapping table)
- Bibliography (9 references, ending at [9] CP16/22)
- 3 TikZ figures (`fig_four_layer_gate.tex`, `fig_audit_architecture.tex`, `fig_product_family.tex`)
- Ref [5] Angelopoulos & Bates 2023 (from v2 PR #17 ad63968, preserved)

## Files in this bundle

- `shielded_qmdp_methods_paper.tex` — v3 edited (40,225 bytes)
- `shielded_qmdp_methods_paper.bib` — unchanged from v2 (3,250 bytes)
- `IEEEtai.cls` — custom class file from TAI template (202,461 bytes)
- `figures/fig_four_layer_gate.tex` — unchanged
- `figures/fig_audit_architecture.tex` — unchanged
- `figures/fig_product_family.tex` — unchanged
- `README_v3_changes.md` — this file

## Overleaf workflow

1. Delete the existing v2 Overleaf project (or archive it)
2. Create new Overleaf project: "Shielded Q-MDP v3 (IEEE TAI)"
3. Upload this entire zip via Overleaf's "Upload Project" option
4. Compile. Verify:
   - **C1** compile clean under IEEEtai
   - **C2** Impact Statement renders between title and abstract as a boxed section
   - **C3** `\markboth` running head appears at top of pages 2+
   - **C4** Ref [5] Angelopoulos & Bates renders correctly, Related Work sentence unchanged, no orphan self-cite
   - **C5** page count — likely 7-8 pages with Impact Statement
5. Download the compiled PDF for submission

## Local repo sync + PR

```powershell
cd D:\shiremoot-finance
# Extract v3 bundle into docs/papers/
Expand-Archive -Path <path-to-this-zip> -DestinationPath docs/papers/ -Force

# Sanity check the diff
git diff docs/papers/shielded_qmdp_methods_paper.tex

# Commit on new branch
git checkout -b fix/shielded-qmdp-v3-ieeetai
git add docs/papers/shielded_qmdp_methods_paper.tex docs/papers/IEEEtai.cls
git commit -m "fix(paper): migrate Shielded Q-MDP paper from IEEEtran to IEEEtai template for IEEE TAI submission

- Switch documentclass IEEEtran -> IEEEtai (TAI custom class)
- Bundle IEEEtai.cls from TAI LaTeX template
- Author block converted from IEEEauthorblock to thanks-based IEEEtai format
- Add markboth running head for journal typography
- Remove IEEEtran-only IEEEpeerreviewmaketitle
- Add mandatory IEEEImpStatement (150 words) between maketitle and abstract
- Add IEEEPARstart drop-cap at Introduction
- hyperref colorlinks per TAI template
- No methodological or empirical changes"

git push -u origin fix/shielded-qmdp-v3-ieeetai

# PR + admin bypass merge
gh pr create --title "Migrate Shielded Q-MDP paper from IEEEtran to IEEEtai for IEEE TAI submission" --body "v3 template migration ahead of IEEE TAI short paper submission. Ref #18 (IEEE Transactions template e05c068) superseded by IEEEtai-specific formatting required by the TAI publisher portal. Preserves all methodological and empirical content from v2. See README_v3_changes.md in docs/papers/ for edit-by-edit diff rationale."
gh pr merge --squash --delete-branch --admin
```

## Submission destination

**ScholarOne at mc.manuscriptcentral.com/tai-ieee** with login `ks947@kent.ac.uk` (existing account surfaced by password-recovery email signed by Prof. Jun Wang, tai.adm@cityu.edu.hk).

The IEEE Publishing Portal (publishingportal.ieee.org) is the new gateway; its "Start submission" button for TAI routes to ScholarOne under the hood. Either entry point lands in the same submission wizard.

**Files to upload** at submission:
1. Compiled PDF (from Overleaf)
2. `shielded_qmdp_methods_paper.tex`
3. `shielded_qmdp_methods_paper.bib`
4. `IEEEtai.cls`
5. `figures/*.tex` (all three)
6. Cover letter (Prof. Jun Wang salutation version from earlier turn)
