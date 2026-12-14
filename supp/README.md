# Supplementary tables

Four tables, each generated from a result file rather than typed. Table numbers here follow
the manuscript's call-outs in Data & code availability; if the target journal renumbers,
change them in one place only (the manuscript) and leave these filenames alone.

| File | Content | Source | Referenced in |
|---|---|---|---|
| `Table_S1_per_fold_arms.csv` | macro-F1 for every training arm × noise level × held-out donor, with mean / min / max across the three folds | `exp/results/e03d_arms.csv` + `e03_f1_v2.csv` (the `hard` and `soft` arms) | §4.8 "every fold is listed in the supplementary tables"; §2.4 |
| `Table_S2_marker_panel.csv` | the 32 genes, one per row, with the state they score | `src/dccar.py: MARKERS` | §4.2, Fig. 2b |
| `Table_S3_audit_items.csv` | all 840 audited items: cell id, vote layer, compartment, fused label, margin, both annotators' labels, whether they agree, whether both declined | `audit/a3_key.csv` + `A3_A.csv` + `A3_B.csv` + `a3_map_B.csv` | §2.2, §4.10 |
| `Table_S4_tau_grid.csv` | indeterminate fraction and determinate-class composition at τ = 0.05 … 0.60 | `exp/results/e02_tau.csv` | §2.2, Fig. 2e, §02 of the protocol |
| `Table_S5_baselines_per_fold.csv` | macro-F1 for each comparator (GCE, co-teaching, Harmony) × noise level × held-out donor, with mean / min / max | `exp/results/e11_baselines.csv` | §2.5, Table 3 |
| `Table_S6_external_transfer.csv` | per-patient composition, confidence, indeterminate fraction, agreement with the training-free reference, and Mahalanobis summary for the GSE290061 transfer | `exp/results/e12_external.csv` | §2.8 |

## Notes a reader will need

**S1.** Seven arms: `hard`, `soft`, `conf_hard`, `conf_soft` (the reported arm), `vote_hard`,
`vote_soft`, `vote20_hard`. `conf_*` prunes by out-of-fold self-confidence; `vote_*` prunes
by annotation-side agreement. `vote20_hard` is a budget-matched variant of the vote rule and
exists only to show that matching the budget does not rescue it. `n_keep` is in the arms file,
not here, to keep the table narrow.

**S3.** 840 rows for 800 unique cells: 40 cells appear twice under different identifiers and
are flagged by `is_repeat`. Inter-annotator statistics **must** exclude them (D-05). The
`fused` and `margin` columns are printed because they are the object of the audit; they were
not visible to either annotator at the time of annotation.

**S3 also carries the 171 disagreements.** They are the input to adjudication, and 129 of
them are in the product compartment. Until a third reader adjudicates, this table supports
agreement claims only — never a truth claim.

**S4.** Only the first row lands inside the pre-specified 15–25% band. That is a weakness of
the threshold procedure, not a property of the data, and is documented as such in
`protocol/02_threshold_selection.md`.

**S5.** Harmony rows exist at 0% and 20% only (CPU budget); the missing levels are `n.a.` in
Table 3, not zeros. All comparators share the same folds, injected label vectors, feature
dimension and 100-epoch budget, so a row difference is attributable to the label rule or the
embedding. `pca/conf_soft` is the reported arm and is the only row that improves at all four
noise levels.

**S6.** The external cohort has no per-cell three-state annotation, so `agree_with_fused`
measures agreement with a training-free reference (the three-view rule recomputed on the
external cells), not accuracy. `indet_frac_model` uses the discovery τ = 0.05 margin;
`fused_indet_frac` is the reference's own indeterminate fraction. `maha_median` is distance
to the discovery latent distribution; internal values are 6.49 (median), 8.93 (p90) and 12.94
(p99), so all three patients sit between the internal 90th and 99th percentiles.

## Regenerating

```bash
python supp/make_supplementary.py
```

The script is deliberately dumb — it joins and reshapes, it does not recompute. If a number
here disagrees with the manuscript, the result file changed and the figure/text must be
regenerated too, not just this table.

## S7 — Sample composition

| File | Content | Source | Used in |
|---|---|---|---|
| `Table_S7_sample_composition.csv` | Cells per compartment after quality control, T-cell fraction, principal non-T content | `data/interim/gse145809_qc.h5ad` (obs counts) | Main text §4.1; previously main-text Table 1, moved to supplement to meet the JBI limit of eight display items |

Cell counts in this table (17,026 / 18,273 / 21,151; total 56,450) were re-derived from the
quality-controlled object and match the main text exactly. The T-cell fractions and non-T
content are the values reported in the first version of the manuscript.
