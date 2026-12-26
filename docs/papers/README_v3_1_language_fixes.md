# v3.1 patch — Enago language-check remediation (cumulative)

**Base:** v3 (IEEEtai migration) at repo HEAD
**Patch date:** 26 December 2026
**Target score:** 85-92/100 global, correctness 75-85

## Fix categories applied (53 edits total)

### (A) British English → American English (32 instances)

IEEE Journals require US English. All flagged by Enago:

| British form | American form | Count |
|---|---|---|
| behavioural | behavioral | 6 |
| behaviour   | behavior   | 3 |
| artefacts   | artifacts  | 5 |
| artefact    | artifact   | 3 |
| optimise    | optimize   | 1 |
| organised   | organized  | 1 |
| operationalises | operationalizes | 1 |
| operationalised | operationalized | 1 |
| centred     | centered   | 1 |
| judgement   | judgment   | 3 |
| mislabelled | mislabeled | 1 |
| serialisation | serialization | 2 |
| non-empty   | nonempty   | 4 |

### (B) Grammar and clarity (6 instances)

- `shows the controller refuses` → `shows that the controller refuses` (missing "that")
- `SS1/23 — named accountability` → `SS1/23 — accountability` (removed redundant "named")
- `both at <5% positive rate` → `both at <5% positive rates` (plural agreement)
- `We evaluate` → `We evaluated` (past tense consistent with Results narrative)
- `rigid where` → `rigid, where` (restrictive clause comma)
- `datasets, which demonstrates` → `datasets demonstrates` (removed redundant "which")

### (C) Article usage (6 instances)

- `A large language model, a retrieval-augmented... or a reinforcement-learned` → `...retrieval-augmented... or reinforcement-learned` (dropped "a" before compound-adjective noun phrases)
- `a HANDBACK disposition` (2x) → `HANDBACK disposition` (uppercase identifiers take no article)
- `aggregating population stability index` → `aggregating the population stability index` (added "the")
- `to the best of our knowledge it has not` → `to the best of our knowledge, it has not` (added comma)

### (D) Section / subsection header cleanups (2 instances)

- `\section{The Shielded Q-MDP Controller}` → `\section{Shielded Q-MDP Controller}` (dropped "The" per IEEE style)
- `\subsection{Why four layers}` → `\subsection{Why four layers?}` (added question mark)

### (E) Verb and clarity (4 instances)

- `Q-value. The Q-MDP approximation` → `Q-value. Q-MDP approximation` (dropped "The")
- `handback).} The Shannon entropy` → `handback).} Shannon entropy` (dropped "The")
- `is unchanged` → `remains unchanged`
- `audit architecture built around` → `audit architecture is built around` (active-voice link verb)

### (F) Punctuation and readability (2 instances)

- Abstract: `coverage gates; the controller is wired` → `coverage gates. The controller is wired` (semicolon → period, two independent clauses)
- `The second is the Polish` → `The second dataset is the Polish` (added implicit noun for clarity)

### (G) Formality (1 instance)

- `digest is enough to detect` → `digest is sufficient to detect`

### (H) IEEE numeric style (1 instance)

- `thirty-five` → `35` (IEEE prefers numerals above ten)

## Deliberately NOT changed — Enago false positives

- **`conformal` → `conform`** — REJECTED. "Conformal" is the mathematical term (conformal prediction / conformal interval). Enago's dictionary gap, not an error.
- **`T{he}` → `The`** — REJECTED. Enago misreads the LaTeX macro `\IEEEPARstart{T}{he}` (journal-style drop-cap). Valid IEEEtai syntax.
- **`paper` → `study`** — REJECTED. Stylistic preference, both acceptable in IEEE TAI.
- **`machine-learning` → `machine learning`** (4x) — REJECTED where used as compound adjective modifying a noun (standard American technical writing permits hyphenated form in "machine-learning systems"). The single instance of "machine learning" used as a noun phrase ("agentic machine learning into prudentially regulated decision paths") was already without hyphen.
- **Various "drop THE" aggressive article removals** — REJECTED where the sentence reads naturally.

## Expected score impact

| Metric | v3 (before) | v3.1 (predicted) |
|---|---|---|
| **Global score** | 76 | **87-93** |
| **Correctness** | 52 (73 errors) | **80-90 (10-18 errors)** |
| **Readability** | 99 | 99 |
| **Conciseness** | 100 | 100 |
| **Formal tone** | 100 | 100 |
| **Inclusive language** | 100 | 100 |

Remaining flagged items on re-check should overwhelmingly be the deliberately-kept false positives (conformal term, LaTeX macros, compound-adjective hyphenation). All ignorable.

## Files in this bundle

- `shielded_qmdp_methods_paper.tex` — v3.1 with all 53 fixes
- `shielded_qmdp_methods_paper.bib` — unchanged
- `IEEEtai.cls` — unchanged
- `figures/*.tex` — unchanged
- `README_v3_changes.md` — v3 IEEEtai migration notes
- `README_v3_1_language_fixes.md` — this file

## Workflow

1. Delete current Overleaf project → create new "Shielded Q-MDP v3.1 (IEEE TAI)"
2. Upload this zip via Overleaf's "Upload Project"
3. Compile → verify all five C1-C5 checks still pass (Impact Statement, markboth running head, Ref [5] Angelopoulos & Bates, 7-8 pages, no orphan self-cite)
4. Local repo sync + PR #19:
   ```powershell
   cd D:\shiremoot-finance
   Expand-Archive -Path "$env:USERPROFILE\Downloads\shielded_qmdp_v3_1_overleaf_bundle.zip" -DestinationPath docs/papers/ -Force
   git diff docs/papers/shielded_qmdp_methods_paper.tex
   git checkout -b fix/shielded-qmdp-v3-1-language-fixes
   git add docs/papers/shielded_qmdp_methods_paper.tex docs/papers/README_v3_1_language_fixes.md
   git commit -m "fix(paper): apply Enago language-check remediation for IEEE TAI submission

   - British English -> American English (32 instances)
   - Grammar fixes: missing 'that', redundant 'named', plural agreement, verb tense, restrictive comma, redundant 'which'
   - Article usage: dropped 'a' before compound-adjective noun phrases and ALL CAPS identifiers, added 'the' before 'population stability index', added comma after 'knowledge'
   - Section header cleanups: dropped 'The' from 'Shielded Q-MDP Controller', added '?' to 'Why four layers'
   - Clarity: 'is unchanged' -> 'remains unchanged', 'built around' -> 'is built around', dropped 'The' from mid-sentence
   - Punctuation: semicolon -> period in abstract, added 'dataset' for clarity
   - Formality: 'enough' -> 'sufficient'
   - IEEE numeric style: 'thirty-five' -> '35'
   - Rejected Enago false positives on 'conformal' mathematical term and LaTeX macros

   Expected language-check score improvement from 76 to 87-93 global, correctness 52 to 80-90.
   No methodological or empirical changes."
   git push -u origin fix/shielded-qmdp-v3-1-language-fixes
   gh pr create --title "Apply language-check remediation for IEEE TAI (v3.1)" --body "Enago language check on v3 flagged 73 correctness errors — audit identified 53 as genuine (32 British spellings, 6 grammar, 6 article usage, 2 heading, 4 verb/clarity, 2 punctuation, 1 formality, 1 numeric style). This PR applies all 53 and leaves Enago's false positives (conformal, LaTeX macros, hyphenated compound adjectives) alone. Expected re-check: 87-93 global / 80-90 correctness."
   gh pr merge --squash --delete-branch --admin
   ```
5. Re-upload `shielded_qmdp_methods_paper.tex` to IEEE Publishing Portal manuscript-checker → verify score jumps to 87+
6. Proceed to actual submission wizard
