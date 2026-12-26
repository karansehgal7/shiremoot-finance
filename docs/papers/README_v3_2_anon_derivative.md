# v3.2-anon — IEEE TAI double-blind submission derivative

**Base:** v3.1.1 at shiremoot-finance SHA `0f1f988` (PR #21)
**Patch date:** 26 December 2026 (~02:55 UK)
**Purpose:** Satisfy IEEE TAI's double-blind peer-review anonymization requirement

## What this bundle contains

Two parallel `.tex` files:

| File | Role | Status |
|---|---|---|
| `shielded_qmdp_methods_paper.tex` | Camera-ready / named | Unchanged from v3.1.1 at SHA `0f1f988` |
| `shielded_qmdp_methods_paper_anon.tex` | Double-blind submission | NEW — this zip adds it |

Both files share the same `.bib`, `IEEEtai.cls`, and `figures/*.tex`.

## Why the derivative — IEEE TAI's double-blind requirement

The Publishing Portal's Article Type confirmation box #8 requires:

> "Authors confirm that the manuscript has been properly anonymised as follows: (1) names, affiliations, and all identifiers of authors are not included within the manuscript, (2) remove author's identifiers from the properties of PDF and MSWord files, (3) a third person voice is used when authors refer to their prior work, (4) exclude acknowledgments, including to funding organisations, from the manuscript during the review process."

The named v3.1.1 (SHA 0f1f988) **violates all four sub-points** by design — it's the camera-ready that discloses author, affiliation, acknowledgements, and open-source repo URL.

v3.2-anon is a surgical derivative that strips those identifiers while preserving every methodological, empirical, and structural element of the paper.

## Changes applied to produce the anon derivative

### (1) Author block — identifiers withheld
```latex
% BEFORE (camera-ready):
\author{Karan Sehgal%
\thanks{Manuscript submitted December 2026...}%
\thanks{K. Sehgal is with Kent Business School, University of Kent,
  Canterbury, Kent CT2 7PE, United Kingdom
  (e-mail: K.Sehgal@kent.ac.uk).}%
\thanks{This paragraph will include the Associate Editor...}}

% AFTER (anonymized):
\author{Author details withheld for double-blind review%
\thanks{Manuscript submitted December 2026.}%
\thanks{Author affiliation and contact details withheld
  for double-blind peer review.}%
\thanks{This paragraph will include the Associate Editor...}}
```

### (2) Markboth running head — name stripped
```latex
% BEFORE: {Sehgal: A Shielded Q-MDP Controller with Verifiable Audit Invariants under PRA SS1/23}
% AFTER:  {Anonymous Submission: A Shielded Q-MDP Controller under PRA SS1/23}
```

### (3) PDF metadata — stripped via hypersetup
```latex
\hypersetup{
  pdftitle={Anonymous Submission for Double-Blind Review},
  pdfauthor={},
  pdfsubject={},
  pdfkeywords={},
  pdfcreator={},
  pdfproducer={}
}
```
This clears author metadata from the compiled PDF's properties pane, which IEEE checks.

### (4) Self-reference framing — third-person rewrite (2 instances)
```
BEFORE (line 198):  "...is the Taiwanese BUSN9860 dataset used in the first author's prior work~\cite{sehgal2024distress}..."
AFTER:              "...is the Taiwanese BUSN9860 dataset used in prior work~\cite{sehgal2024distress}..."

BEFORE (line 641):  "The Taiwanese BUSN9860 dataset was used in the first author's prior work..."
AFTER:              "The Taiwanese BUSN9860 dataset was used in prior work..."
```
The `\cite{sehgal2024distress}` citation itself is preserved — IEEE double-blind explicitly permits self-citations; it's the in-text framing ("our work" / "first author's work") that must become third-person. Reviewers see the bibliography anyway.

### (5) GitHub repo URL — withheld
```
BEFORE (line 375):  \url{https://github.com/karansehgal7/shiremoot-finance}
AFTER:              "Source code and reproducibility pipeline available at an
                     anonymised repository; URL withheld for double-blind review
                     and will be disclosed in the camera-ready version upon acceptance."
```
The GitHub username `karansehgal7` directly identifies the author — the URL has to go.

### (6) Acknowledgements section — commented out with rationale
The entire Acknowledgements section (which thanks Khawar Naveed Bhatti + lists library maintainers + "author's own" attribution) is replaced with a placeholder comment block:
```latex
% ===================================================================
% Acknowledgements section omitted for double-blind peer review.
% Will be restored upon acceptance to disclose: MSc dissertation
% supervision, open-source library maintainers, and author attribution
% for SS1/23/FS2/24 interpretation.
% ===================================================================
```

## What's deliberately UNCHANGED from v3.1.1

- Title (anonymized version uses the same scientific title; the title itself doesn't identify)
- Impact Statement content
- Abstract body
- All §II-§VII section content, equations, figures
- All 35 integration assertions references
- The `.bib` file (self-citation permitted; bib key `sehgal2024distress` stays)
- Theta thresholds, SS1/23 Principle references, empirical tables
- Appendix A hypothesis-to-rule mapping

## Verification — 12 anonymization checks passed

Automated grep sweep confirmed ZERO occurrences of:
- "Karan Sehgal" (author name)
- "K.Sehgal" / "K. Sehgal" (abbreviated name)
- "Kent Business School" / "University of Kent" / "Canterbury" (affiliation)
- "Sehgal: A Shielded" (markboth running head)
- "first author's" (self-reference framing)
- "Khawar Naveed Bhatti" (acknowledged name)
- "author's own" (acknowledgements phrase)
- "karansehgal" (GitHub username)
- "zenodo" / "10.5281/" / "25268320" (author-linked DOI)
- "@kent.ac.uk" (email domain)
- "our work" / "our prior" / "we previously" (first-person framing)

## Overleaf workflow

**Separate Overleaf project for the anon version** — do NOT mix with the v3.1.1 camera-ready project (they'd conflict on `shielded_qmdp_methods_paper.tex`'s identity).

1. Create new Overleaf project: "Shielded Q-MDP v3.2-anon (IEEE TAI double-blind)"
2. Upload this zip via "Upload Project"
3. Set the main document to `shielded_qmdp_methods_paper_anon.tex` (Overleaf menu → Main document)
4. Compile → verify:
   - Title page shows "Author details withheld for double-blind review"
   - Running head (top of pages 2+) shows "Anonymous Submission: A Shielded Q-MDP Controller under PRA SS1/23"
   - No Acknowledgements section before bibliography
   - PDF Properties (right-click PDF in Overleaf → Properties, or File → Document Properties in Acrobat after download) shows empty Author field
   - Everything else renders identically to v3.1.1 (Impact Statement, 7-8 pages, figures, tables, Ref [5] intact)
5. Download the compiled anonymized PDF for submission

## Repository workflow — PR #22

Commit the anon derivative as a NEW parallel file (keeps v3.1.1 camera-ready intact).

See the chat for the full PowerShell sequence.

## Publishing Portal re-upload

At the Upload Manuscript step of the submission wizard:
1. Delete the current upload (`shielded_qmdp_methods_paper.tex` v3.1.1 named)
2. Upload the compiled **anonymized PDF** (`shielded_qmdp_methods_paper_anon.pdf` from Overleaf)
3. Also upload the source: `shielded_qmdp_methods_paper_anon.tex` + `.bib` + `IEEEtai.cls` + `figures/*.tex`
4. **Now** the box #8 "I confirm the manuscript has been properly anonymised" is truthful — tick it

## Post-acceptance: restoring the camera-ready

After IEEE TAI accepts the paper, the camera-ready version uses `shielded_qmdp_methods_paper.tex` (the named v3.1.1 file). The reverse transformation:
- Restore author block with name/affiliation/email
- Restore markboth with "Sehgal:" running head
- Restore `\cite{sehgal2024distress}` in-text framing to first-person where appropriate (optional — the anonymized third-person framing reads fine)
- Restore GitHub URL in reproducibility footnote
- Uncomment the Acknowledgements section

The named v3.1.1 file is already on repo main at SHA 0f1f988 — just swap which .tex is submitted, no further work needed.
