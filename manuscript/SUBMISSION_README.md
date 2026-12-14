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
| Section order | Intro, Related work, Methods, Results, Discussion, Conclusion | matches | OK |
| Statement of Significance | ≤ 150 words, four columns, at end of Introduction | 149 words, four columns, end of §1 | OK |
| Graphical abstract | required, ≥ 1328 px wide | 1665 × 581 px, 180 mm at 300 dpi | OK |
| Data availability | repository link mandatory (Elsevier Option C) | statement names the archive; **DOI still a placeholder** | LOCAL REPO READY, NOT PUSHED |
| References | volume / pages / DOI | all 18 checked against Crossref | OK |

## Files

| File | What it is |
|---|---|
| `manuscript/manuscript_jbi.md` | **The submission text.** Sections 1–6, declarations, references, captions, Tables 1–2 |
| `manuscript/cover_letter_jbi.md` | Cover letter |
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

## Still needed from the authors (cannot be automated)

1. **Author list, affiliations, corresponding author e-mail.** Placeholders `[A1]`–`[A4]` at the top.
2. **Archive DOI — the only blocking item.** The repository side is finished: English `README.md`
   with the reproduction order and a result-to-claim map, `LICENSE` (MIT, explicitly excluding the
   GEO matrices), `CITATION.cff`, and a `.gitattributes` that pins `data/splits/*.csv` to raw bytes
   so the sha256 values in `manifest.json` survive a Linux clone. A clean clone was verified: both
   split digests match the manifest, no `.h5ad`/`.tar` is tracked, total 20 MB. What is missing is an
   upstream: `git push` requires a GitHub account and a network that reaches github.com, and the
   Zenodo DOI exists only after the first release. The statement already reads
   `https://doi.org/[Zenodo DOI]`; fill that and the GitHub mirror URL in one pass, then update
   `CITATION.cff`.
3. **CRediT statement.** Role list is stubbed with the standard taxonomy; initials per author needed.
4. **Funding statement.** Either the grant numbers or the "no specific grant" sentence, which is
   already drafted — confirm which.
5. **Ethics statement.** Drafted as "public de-identified data, no new human-subjects data"; the
   corresponding author must confirm the institutional position, since the audit used human
   annotators.
6. **Annotator identity disclosure.** Methods 3.9 states the blinding but not whether either
   annotator is an author. Reviewers of label-audit papers ask this; decide and we insert one clause.
7. **Adjudication of the 129 product-cell disagreements.** Currently reported as agreement, never as
   truth. A third reader would let the audit claim correctness on a subset; without it, the
   limitation stands as written.
8. **Generative-AI statement**, if any AI tool was used beyond routine spelling/grammar.
9. **APC route.** Subscription model is selected in the cover letter; confirm at submission so the
   OA fee is not applied by default.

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
