# JBI submission package — status

Target: *Journal of Biomedical Informatics*, Research Paper, subscription (non-OA) route, no APC.
Built 2026-12-14 from `manuscript_v0.md` (the long version, 11,459 words). That file is kept as the
record of the full analysis; **do not submit it** — it exceeds the length and display-item limits.

## Hard limits and where we stand

| JBI requirement | Limit | This package | Status |
|---|---|---|---|
| Body text | ≤ 6,000 words | 5,982 (tables excluded) | OK |
| Abstract | ≤ 300 words, structured (Objective/Methods/Results/Conclusion) | 297, four headed parts | OK |
| Figures + tables | ≤ 8 | 6 figures + 2 tables | OK |
| Keywords | 1–7 | 7 | OK |
| Highlights | 3–5 bullets, ≤ 85 characters each | 5 bullets, 60–73 characters | OK — see `highlights_jbi.md` |
| Section order | Intro, Related work, Methods, Results, Discussion, Conclusion | matches | OK |
| Statement of Significance | ≤ 150 words, four columns, at end of Introduction | 149 words, four columns, end of §1 | OK |
| Graphical abstract | required, ≥ 1328 px wide | 1665 × 581 px, 180 mm at 300 dpi | OK |
| Data availability | repository link mandatory (Elsevier Option C) | repository public, two releases published; DOI not yet issued, so the statement points at the GitHub URL | PARTIAL |
| References | volume / pages / DOI | all 18 checked against Crossref | OK |

## Files

| File | What it is |
|---|---|
| `manuscript/manuscript_jbi.md` | **The submission text.** Sections 1–6, declarations, references, captions, Tables 1–2 |
| `manuscript/cover_letter_jbi.md` | Cover letter |
| `manuscript/highlights_jbi.md` | Five highlights, 60–73 characters each, with the manuscript location of every claim |
| `figs/jbi/Fig1_framework.*` | Framework and gates (a, b) |
| `figs/jbi/Fig2_labels.*` | Label layer (a–f) |
| `figs/jbi/Fig3_noise_and_pruning.*` | Noise estimation and cleaning gain (a–e) |
| `figs/jbi/Fig4_reliability.*` | Calibration, conformal, variance (a–c) |
| `figs/jbi/Fig5_boundary_and_donor.*` | Donor probes (a–c) + stress grid and shift detection (d–f) — **new composite** |
| `figs/jbi/Fig6_comparators_and_transfer.*` | Comparators (a) + external cohort (b–d) |
| `figs/jbi/FigS1_human_audit.*` | Supplementary figure: human audit (a–c) |
| `figs/jbi/GraphicalAbstract.*` | Graphical abstract |
| `figs/jbi/CAPTIONS.md` | Captions (also at the end of the manuscript) |
| `supp/Table_S1–S7*.csv` | Supplementary tables (S7 is the sample composition, formerly main-text Table 1) |

Each figure exists as PDF (vector, preferred), PNG 300 dpi, and TIFF 300 dpi with LZW compression.

## What changed relative to the 11,459-word version

- Cut to 5,982 words: Results 5,327 → 2,685, Methods 2,394 → 1,488, Discussion 1,701 → 884.
  What was cut is moved into the supplement or dropped, not silently weakened: the leakage
  experiment is now one panel (Fig. 2f), the factorial's arm-by-arm table is in the text only as
  the numbers needed for the argument, and the audit's item-level data stay in Table S3.
- New §2 Related work (276 words), which the long version did not have.
- New §6 Conclusion, as JBI requires a standalone conclusion with applicability.
- Statement of Significance added; the manuscript type converted from a general research article
  to the JBI "Research Paper" structure.
- References renumbered by first appearance and completed with volume, pages and DOI.
- Figures renumbered: old Fig. 4 (donor) and Fig. 6 (boundary) merged into the new Fig. 5; the audit
  figure became Fig. S1; the sample-composition table became Table S7.

## State of the submission

Settled and in the manuscript: two authors (Guye Jin, Xinyan Zhang), one shared affiliation, a
corresponding author with e-mail, CRediT roles, the "no specific grant" funding sentence, an
ethics statement, a generative-AI statement and a data-availability statement that names the
repository tag rather than a DOI that does not exist. The repository is public at
https://github.com/Sarathon9/t05-cart-labelling with tags `v1.0.0` and `v1.0.1` and a published
release; `.zenodo.json` carries the archival metadata so that a Zenodo record, when one is created,
cannot inherit placeholder fields. No bracketed placeholder remains in the text.

Two statements were asserted rather than merely drafted, and the corresponding author should read
them once before upload:

1. **Ethics.** "required no ethics approval under institutional policy" is a claim about the
   institution, not about the data. If that is not how the institution sees an audit performed on
   public de-identified data by two in-house annotators, the sentence has to change.
2. **Annotator identity.** Methods 3.9 now states that both annotators are authors of this work.
   If either annotator is not an author, that clause must be rewritten to name the recruitment and
   compensation instead.

Open:

1. **Archive DOI.** Zenodo's GitHub integration has not produced a record for either release, so
   the statement names the GitHub URL. Elsevier accepts a persistent repository link under Option
   C; a DOI can be added at proof stage without changing the claim.
2. **Submission route.** The cover letter selects the subscription model. The OA fee applies only
   if the open-access option is chosen in the submission system.

Deliberately not done, and stated as such in the text: adjudication of the 129 product-cell
disagreements (the audit claims agreement, never truth), and any scVI baseline (the comparison is
limited to the three implemented and to the representation control).

## Regenerating the artefacts

```
python exp/e13_fig_jbi.py            # 6 figures + S1 + composite Fig 5
python exp/e13b_graphical_abstract.py
python supp/make_supplementary.py    # S1–S6 (S7 is written once, it is a static table)
```

Word counts, panel letters and the reference numbering were checked after the last edit; if you
change the text, re-run the counter rather than trusting this file:

```
python - <<'PY'
import re
t=open('manuscript/manuscript_jbi.md',encoding='utf-8').read()
b=t.split('## 1. Introduction')[1].split('## Declarations')[0]
lines=[l for l in b.split('\n') if not l.strip().startswith('|')]
print(sum(len(re.findall(r'\S+',l)) for l in lines))
PY
```
