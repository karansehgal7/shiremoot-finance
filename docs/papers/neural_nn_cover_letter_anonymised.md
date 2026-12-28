# Cover Letter — Neural Networks (Elsevier) Submission (Anonymised Draft v1)

**Status**: anonymised draft prepared for Elsevier double-blind review workflow. To be finalised in April 2027 ahead of May 2027 submission once the IEEE TAI first-decision outcome is known.

**Companion to**: `docs/papers/neural_shielded_qmdp_nn.tex` (Draft 1 at SHA `ccd1dd3`)

---

## Letter body

Dear Editor-in-Chief, *Neural Networks*,

Please find attached the manuscript **"Neural Implementation of the Shielded Q-MDP Controller: CNN-RNN State Belief, RAG-Grounded GRPO Inference, and Differentiable Conformal Shielding under PRA SS1/23"** submitted for consideration as a Regular Research Article in *Neural Networks*.

### 1. Significance and positioning

This manuscript sits at the intersection of three research threads that have developed largely in isolation but whose combination the authors argue is now unavoidable for deploying reinforcement learning agents in named-accountability regulatory settings: (i) distributional and risk-sensitive deep reinforcement learning, (ii) conformal-prediction-based runtime safety certificates that provide distribution-free coverage guarantees without requiring access to a dynamics model, and (iii) retrieval-augmented inference-time search that lets a policy condition on a versioned regulatory corpus retrieved at decision time rather than compiled into the policy at training time.

The paper makes an *architectural* contribution: it shows how a causal 1D-CNN feature extractor, a GRU or Mamba state-space belief encoder, a QR-DQN distributional Q-head, a four-layer differentiable conformal shield (ICP point score, CQR lower bound, Shannon-entropy handback, QR-DQN tail-risk CVaR floor), a cross-attention RAG conditioning layer, and a GRPO champion-challenger inference loop can be composed into a single end-to-end differentiable controller whose runtime invariants are enforceable under the UK Prudential Regulation Authority's Supervisory Statement 1/23 Model Risk Management expectations without requiring post-hoc policy modification. SHA-256 commit-digest persistence provides cryptographically verifiable audit trails for the per-action decisions the controller makes.

### 2. Why *Neural Networks*

*Neural Networks* is the venue of record for architectural contributions in biologically-inspired and systems-level neural computation, and this manuscript's cross-attention conditioning, state-space belief tracking, and distributional Q-head modifications all extend methods originally published in *Neural Networks* and sister venues. The paper does not fit a pure safety or pure finance-RL venue: the central contribution is the *architecture* of the shielded controller, not a safety-framework abstraction nor a trading-strategy demonstration. The reviewer pool at *Neural Networks* is uniquely well-placed to assess the architectural novelty of the proposed end-to-end composition.

### 3. Ethical parallel-submission disclosure

We draw the Editor's attention to the fact that a *related* framework paper, **"A Shielded Q-MDP Controller with Verifiable Audit Invariants for Partially Observable Decision Systems under PRA SS1/23"** (Manuscript ID TAI-2026-Dec-A-03129), was submitted to *IEEE Transactions on Artificial Intelligence* on 26 December 2026 and is currently under peer review.

**The two papers are not duplicative.** The relationship between them is the standard framework-paper + neural-implementation-paper pattern found in the safe-RL literature (c.f. CPO's framework paper and later neural implementations of it):

| IEEE TAI paper (TAI-2026-Dec-A-03129) | *Neural Networks* paper (this submission) |
|---|---|
| Framework: safety methodology, four-layer shield as *mathematical object*, PRA SS1/23 compliance invariants | Implementation: neural *architecture* realising that framework end-to-end |
| Controller type: tabular / linear Q-MDP | Controller type: deep 1D-CNN + GRU/Mamba + QR-DQN + GRPO |
| Core contribution: *that* the shield is well-defined and provides distribution-free coverage | Core contribution: *how* to make every layer differentiable, composable, and runtime-enforceable in a single forward pass |
| Experiments: tabular anchors on BUSN9860 + Polish Companies Bankruptcy under the framework | Experiments: neural variants on the same anchors with 7-axis ablation over architectural choices |

The *Neural Networks* paper explicitly cites the IEEE TAI submission as `\cite{authorPriorFramework}` in its Related Work (§3) and Problem Formulation (§2); at Elsevier double-blind step this citation will be anonymised by stripping identifying bib fields and rewording the sentence to "...a parallel submission under review develops the tabular framework version of this controller..."

To the best of our knowledge, this parallel disclosure satisfies Elsevier's "Publishing Ethics" policy on parallel submissions, which permits related but non-duplicative companion work in different venues provided each manuscript stands independently and the relationship is disclosed to each editor. The two manuscripts share no text, no figure, and no empirical table; they share only the framework-paper citation and the dataset provenance footnote required for honest reproducibility.

**[Variant 3a — TAI status "under review" at submission time]**: As of this letter's date, the IEEE TAI submission remains under peer review with no decision reached.

**[Variant 3b — TAI status "accepted" at submission time]**: Since the date of this manuscript's drafting, the IEEE TAI submission has been accepted for publication (final DOI to be assigned); the Related Work citation has been updated to the formal citation pattern.

**[Variant 3c — TAI status "revise & resubmit" at submission time]**: The IEEE TAI submission has received a request for revision; the companion *Neural Networks* submission is independent of that revision cycle, and the neural-implementation contribution does not depend on the outcome of the framework paper's revisions.

*Only one of 3a / 3b / 3c will remain in the final submission letter.*

### 4. Suggested reviewers

Three suggested reviewers whose expertise matches the manuscript's architectural scope (COI-cleared, see §5):

- **Reviewer 1** — senior academic with established record in distributional reinforcement learning and safe RL; multiple publications in *Neural Networks* on risk-sensitive value learning
- **Reviewer 2** — academic specialising in state-space models and recurrent architectures for long-horizon sequential decision-making; strong record in SSM comparison methodology
- **Reviewer 3** — academic working at the intersection of retrieval-augmented learning and policy conditioning; relevant expertise in cross-attention mechanisms for structured external evidence

*Full names, affiliations, and email addresses are provided in the Elsevier Editorial System's Suggested Reviewers field and are omitted here to keep this letter anonymisable for double-blind workflow.*

### 5. Conflict of interest exclusions

The authors request that the following not be assigned as reviewers:
- **Authors of the ICP/CQR foundational work** cited as Angelopoulos & Bates (2023) and Romano et al. (2019) — the manuscript relies on their methods and an author review would risk under-crediting the extension
- **Researchers currently affiliated with the Bank of England, Prudential Regulation Authority, or Financial Conduct Authority** — the paper's regulatory framing could be read as critical of specific supervisory practice and we wish to avoid any perceived policy-industry entanglement
- **Researchers at Anthropic PBC** — the paper's cryptographic-accountability framing overlaps with themes in that organisation's publications and we wish to avoid optics concerns
- **Researchers at the author's own affiliation (Kent Business School, University of Kent)** — standard same-institution COI

### 6. Compliance statements

- **Data availability**: all data used in experiments are from public sources (UCI ML Repository Taiwanese Bankruptcy and Polish Companies Bankruptcy datasets); anonymised reference artefacts bundled in a Zenodo deposit referenced in the manuscript
- **Code availability**: implementation code will be released under an Apache 2.0 license upon acceptance; a separate anonymised code bundle is available on request during review
- **Funding**: no external funding to declare
- **Competing interests**: none to declare beyond the related-work disclosure in §3 above
- **Authorship**: single author; no ghost or honorary authorship; prior supervisor acknowledged in the manuscript's Acknowledgements section with explicit scope-limited attribution
- **Preprint policy**: a preprint has not been posted to arXiv at the time of this submission; a Zenodo deposit of a prior framework draft (DOI 10.5281/zenodo.25268320) is referenced in §1 of the manuscript. Elsevier's sharing policy allows preprint deposits; no concurrent arXiv preprint will be posted until an editorial decision is reached

We look forward to the review process and are grateful for the Editor's consideration.

Yours sincerely,

**[Anonymised Author]**
[Institutional Affiliation — anonymised]
[Correspondence email — anonymised]
ORCID: [anonymised for double-blind]

---

## Preparation notes (not part of the letter)

- **Variant selection**: finalise 3a vs 3b vs 3c based on TAI status at 1 May 2027. Current best-estimate: TAI first decision due 26 Jan–24 Feb 2027, so by May the status will be one of {accept, minor revisions, major revisions, reject} — all of which have a corresponding paragraph above
- **Reviewer names**: not included in this file to keep it safe to commit publicly; maintained in a separate non-tracked note. Three concrete names drafted from the Neural Networks editorial board + recent *Neural Networks* authors in SSM / distributional RL / RAG space, cross-checked against publication conflict-of-interest in the last 3 years
- **Word count**: ~1,100 words in body (excluding compliance list) — fits Elsevier's informal 2-page cover letter norm
- **Companion artefacts to upload**: anonymised .tex + compiled anonymised PDF + Zenodo data DOI + this cover letter rendered to PDF via Pandoc at submission time
