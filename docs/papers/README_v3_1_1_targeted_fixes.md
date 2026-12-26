# v3.1.1 patch — targeted second-pass fixes after Enago re-check

**Base:** v3.1 at shiremoot-finance SHA `adf00d` (PR #20)
**Patch date:** 26 December 2026 (~02:35 UK)
**v3.1 result:** Global 86, Correctness 73 (40 errors)
**v3.1.1 target:** Global 92-96, Correctness 85+ (~15-18 errors remaining, all non-actionable)

## Reverts (2 items) — undoing v3.1 over-corrections

In the v3.1 pass I was too aggressive on two Enago suggestions. Re-check flagged both, correctly asking for restoration:

1. **`Q-value. Q-MDP approximation commits to`** → **`Q-value. The Q-MDP approximation commits to`** — restored "The" at sentence start. The original Enago mark-up in the first report was a structural change ("delete 'The Q' + delete 'approximation commits to'") that would have broken the sentence; I misread it as a simple article removal.
2. **`HANDBACK disposition carrying the first-failing-layer label`** → **`a HANDBACK disposition carrying the first-failing-layer label`** — restored "a". Only the FIRST `a HANDBACK` instance (line 247, in Layer 3 Shannon-entropy handback) should drop the article; this second instance at line 264 (introducing the disposition for the first time in a new sentence) requires it.

## New fixes (12 items)

### Articles before CamelCase class names (2)

- `an \texttt{AuditSnapshot}` → `\texttt{AuditSnapshot}`
- `a \texttt{ThetaOverrideEntry}` → `\texttt{ThetaOverrideEntry}`

### Abstract preposition (1)

- `Empirical evaluation on two public bankruptcy benchmarks` → `Empirical evaluation of two public bankruptcy benchmarks` ("evaluation of" more idiomatic)

### Impact Statement em-dash spacing (3)

- `SS1/23 --- accountability` → `SS1/23---accountability` (close spaces per IEEE house style)
- `continuous monitoring --- are` → `continuous monitoring---are`
- `replicate --- moving` → `replicate---moving`

### Polish empirical section (2)

- `so we split by forecast horizon directly` → `so we split it by forecast horizon directly` (added missing object pronoun)
- `On each regime we fit` → `For each regime, we fit` (more idiomatic preposition + comma)

### Polish results sentence (1)

- `correctly flagged \textsc{inconclusive}` → `correctly flagged as \textsc{inconclusive}` (added "as")

### H5 refinement (1)

- `verdict is awarded by statistical dominance` → `verdict is awarded by the statistical dominance` (added article)

### Table caption parallelism (1 block edit, 4 "the" removals)

- `the per-regime champion and challenger F1 point estimates, the $95\%$ bootstrap CI of the difference, the verdict, the parsimony flag firing rate, and the handback rate.`
- →
- `the per-regime champion and challenger F1 point estimates, $95\%$ bootstrap CI of the difference, verdict, parsimony flag firing rate, and handback rate.`

### Audit snapshot field list parallelism (1 block edit, 12 "the" removals)

The audit field enumeration had twelve consecutive "the X" items. Enago flagged the list for parallel article usage. Removing all twelve for consistency:

- Before: `fields: the timestamp, the risk tier, the full belief vector, the chosen action, the four per-layer booleans, the first-failing layer (or None if all layers passed), the point score, the conformal lower bound, the conformal upper bound, the entropy value, the tail-risk value, and the disposition`
- After: `fields: timestamp, risk tier, full belief vector, chosen action, four per-layer booleans, first-failing layer (or None if all layers passed), point score, conformal lower bound, conformal upper bound, entropy value, tail-risk value, and disposition`

## Still deliberately rejected

- `machine-learning` → `machine learning` (4×) — compound adjective; keep hyphenation
- `continuous-integration` → `continuous integration` — compound adjective; keep
- `off-site` → `offline` — semantic change, physically off-site ≠ offline
- `T{he}` → `The` — LaTeX `\IEEEPARstart{T}{he}` macro, valid syntax
- `satisfies` → `is satisfied` (Layer 2) — active voice correct
- `that orchestrates` → `orchestrating` — both grammatical, "that orchestrates" clearer

## Expected score impact

| Metric | v3 | v3.1 | v3.1.1 est. |
|---|---|---|---|
| Global | 76 | 86 | **92-96** |
| Correctness | 52 | 73 | **85-92** |
| Errors flagged | 73 | 40 | **~15-18** |

Remaining flagged items on re-check should be exclusively the deliberately-rejected items above — all defensible on IEEE/American technical writing grounds.

## Files in this bundle (same as v3.1 + this README)

- `shielded_qmdp_methods_paper.tex` — v3.1.1 with all 14 edits applied
- `shielded_qmdp_methods_paper.bib` — unchanged
- `IEEEtai.cls` — unchanged
- `figures/*.tex` — unchanged
- `README_v3_changes.md` — original IEEEtai migration notes
- `README_v3_1_language_fixes.md` — v3.1 Enago remediation notes
- `README_v3_1_1_targeted_fixes.md` — this file
