# 03 · Deviation log

Every entry records a place where what was executed differs from what was specified, or
where an earlier write-up asserted something the code does not do. Entries are not
reworded to sound intentional; where a deviation was a mistake, it says so.

Format: **specified → executed**, why, effect on the reported number, where it is now
reflected.

---

### D-01 · Cleaning implementation replaced, and the mechanism claim withdrawn

**Specified.** Confident learning [Northcutt 2021] estimates the noise rate; cells are
pruned by the inverse-noise posterior it returns; remaining cells keep soft targets.

**Executed.** The inverse-noise posterior proved numerically unstable on 26k × 50 inputs
(the posterior collapsed toward the prior at high injected rates). Replaced with a direct
out-of-fold self-confidence: nested 3-fold CV inside each training fold, prune the lowest
quintile of `p(y_given | x)`, soft targets elsewhere.

**Effect.** The gain is +0.010 (folds −0.003 / +0.018 / +0.014), not the previously
reported +0.012, and a clean re-run of the identical configuration returns +0.012 with D1 at
+0.002 — the difference is numerical non-determinism in the nested CV, not a change of
method. See D-04 for how this is now quoted.

**And the mechanism claim was wrong.** The 2 × 2 factorial (soften only / prune only /
both) shows soft-alone is harmful (−0.000 to −0.006), prune-alone fades to zero at high
noise, and only the combination is stable at ~+0.019. The earlier statement that cleaning
"works by removing wrong labels" is deleted. A rule with 3.3× worse error removal gives the
same gain, which is direct evidence against the removal mechanism.

**Reflected in.** §2.4, Fig. 3b–c, Table 2, Methods 4.4, Discussion §3.2.

---

### D-02 · Conformal prediction was stratified by donor, not by class

**Specified (as written).** Mondrian / class-conditional conformal, thresholds per class,
"guaranteeing nominal coverage".

**Executed.** `e06_bayes_conformal.py` groups the calibration set by **donor**, takes a
quantile per donor, and uses `q_hat = max(qs)`. No class conditioning anywhere.

**Effect.** The reported 89.4% is a donor-transfer coverage, not a class-conditional one.
The number is unchanged and still correct for what was run; only its description was wrong.
Fig. 5's axis tick read "class-conditional" and now reads "Mondrian (donor-stratified)".

**Reflected in.** §2.6, §4.6, Fig. 5, `figs/en/CAPTIONS.md`, and the Chinese 课题说明
(§3.3 and §4.4, corrected 2026-12-07).

---

### D-03 · "Guarantee" withdrawn

**Specified (as written).** 89.4% at a 90% nominal level, presented as the coverage
guarantee that conformal prediction provides.

**Correct reading.** Calibration cells and test cells come from different donors, so
exchangeability does not hold and no finite-sample guarantee applies. 89.4% is an empirical
transfer result.

**Why this is an improvement.** It converts an unearned theorem into a finding: donor
identity is approximately ignorable at the score level. A weaker claim that survives review
beats a stronger one that does not.

**Reflected in.** §2.6, §4.6, Discussion, and the 课题说明 (2026-12-07).

---

### D-04 · The "95% CI" was a min/max

**Specified (as written).** +0.012 with a 95% CI of 0.002–0.018.

**Fact.** `e03c_summary.json` stores `delta_f1_ci95 = [0.00244, 0.01779]`, which are exactly
the D1 and D3 fold values. No bootstrap was run; with three donors a bootstrap of the mean
is not available anyway.

**Effect.** The paper now reports the span of the three folds (−0.003 to +0.018) plus the
run-to-run range (0.010–0.012), and states explicitly that this is not a confidence
interval. A reviewer who asks for the bootstrap script will be told there isn't one.

**Reflected in.** §2.4, Table 2, Methods 4.9, 课题说明 Table 3.

---

### D-05 · Audit sample: 840 rows → 800 unique cells

**Specified.** 800 unique cells plus 40 repeats, agreed before annotation.

**Executed and mis-reported.** Inter-annotator statistics were first computed on all 840
rows, which treats 40 cells twice and violates independence. Recomputing on the 800 unique
cells changes κ by <0.01 but is the correct quantity.

**Reflected in.** §2.2, Methods 4.10, `audit/a3_fair.md` (appendix table).

---

### D-06 · Audit population: full corpus → product side primary

**Specified.** Stratified sample from all 56,450 post-QC cells.

**Problem.** 248 of the sampled cells are leukapheresis, where the task is lineage
assignment rather than a three-way state call, and agreement there is easier. Reporting the
corpus-wide κ therefore describes a population the labels are not used on.

**Effect.** Primary values are now product-side (κ 0.666 across four categories, 0.870
among cells where both annotators commit); the full-sample values (0.708 / 0.887) are a
sensitivity check. The earlier headline κ 0.708 should not be quoted as the audit result.

**Reflected in.** §2.2, §2.2 limitations, 课题说明 §4.1.

---

### D-07 · The λ = 0 adversarial control was added after seeing the loss

**Specified.** GRL adversarial training versus no adversarial branch.

**Added afterwards.** A λ = 0 control (branch present, reversal disabled).

**Why.** Without it, the ~2-point F1 loss could be attributed to gradient reversal, which is
the interpretation a reader would reach by default. The control shows the loss is caused by
the additional branch, not by the reversal — so the paper's negative result is stronger, but
the control is post hoc and is labelled exploratory.

**Reflected in.** §2.5, Methods 4.5.

---

### D-08 · One-hot separability: 0.9997 → 0.998

Recomputation from `e05b_summary.json` gives 0.998. The 0.9997 figure came from an earlier
run at a different epoch count and was never regenerated. Corrected everywhere.

---

### D-09 · W2 is a detection rate, not a supervised reference mapping

The draft described W2 as "supervised reference mapping". `dccar.three_scores` computes
`(sub > 0).mean(1)` — the binary detection rate of the same panel. Corrected in the
manuscript, the figure caption, and the 课题说明.

---

### D-10 · The calibration target was left qualitative and operationalised afterwards

**Specified.** "ECE substantially reduced."

**Problem.** A qualitative target cannot be met or missed, which makes endpoint 4 in
Table 2 unfalsifiable as written. The operationalisation used afterwards was ECE < 0.05,
which 0.022 clears by a wide margin.

**Status.** Reported as met, with the operationalisation flagged. This is the weakest line
in Table 2 and it is left in rather than quietly tightened.

---

### D-11 · Fig. 3b–c were drawn from a superseded result file

`e03_f1.csv`'s `cleaned` arm uses the replaced cleanlab posterior (D-01), so the figure
contradicted the text even before this revision — the plotted cleaning arm was negative.
Panels now read `e03d_arms.csv`. `e03_f1.csv` is retained but no script may read it; that
rule is written into the caption.

---

### D-12 · Training epochs

The library default is 220. The label-noise experiments used 100 (`N_EPOCH` in E03 / E03c /
E03d) and the stress grid used 70 (E07). Any number quoted as "220 epochs" is wrong.

---

### D-13 · No external cohort

**Specified.** A transfer panel on GSE290061 (three infusion-product samples, no
retraining).

**Status.** Not done. Metadata and barcodes are staged in `data/raw/GSE290061/`; expression
matrices are not downloaded. Until it is run, every generalisation statement in the paper
is internal to one dataset and is written as such.

---

### D-14 · No strong baselines

**Specified.** scVI and Harmony at the feature level; co-teaching and GCE at the label
level.

**Status.** Not run. §1 cites all four and §3.3 lists the omission as a limitation. A
reviewer will ask, and the current answer is "not done", not "no difference".

---

### D-15 · Chinese 课题说明 corrected on 2026-12-07

Four statements in the teacher-facing document were inconsistent with the code: conformal
stratified "by class" (D-02), "guarantee" (D-03), "+0.012, CI [0.002, 0.018]" (D-04), and
the monotone dose-response with a 2.9 pp endpoint (D-01). All four were rewritten, and the
audit result (D-05, D-06) was added to §4.1. The document's own limitations section now
carries the abstention-rule defect as an identified-but-unfixed problem rather than as
"pending human review".

---

### D-16 · Strong baselines added, scVI substituted by Harmony

**Specified.** Section 1 cites scVI, Harmony, co-teaching and GCE; the Results were to
compare against all four.

**Executed.** `exp/e11_baselines.py` runs GCE (q = 0.7), co-teaching (two networks, 80% keep,
10 warm-up epochs) and a Harmony-corrected 50-d PCA under the identical backbone, folds,
injected label vectors and 100-epoch budget (Table 3, S5). scVI was **not** run: `scvi-tools`
could not be installed in the `t05` environment within a reasonable budget, and a CPU-only
fit over 39,424 cells was judged too costly for the marginal information once Harmony already
supplied the representation-level comparator. The omission is stated in the author notes and
must be stated in the cover letter; the text does not claim scVI.

**Effect.** GCE is inert (+0.003 at 0–20%, −0.004 at 30%); co-teaching is a mid-range effect
(+0.017 at 10%, +0.015 at 20%) that vanishes at 0% and 30%; Harmony loses 1.7 and 1.0 points
at 0% and 20%. The reported arm is the only one that improves at all four levels
(+0.010/+0.019/+0.018/+0.019). These are new rows, not revisions of existing numbers.

**Where reflected.** §2.5, Table 3, Discussion §3, S5, `e11_summary.json`.

---

### D-17 · External cohort added, and its endpoint is agreement rather than accuracy

**Specified.** §2.7's text said "a genuine test requires the external cohorts described in
Section 4"; the plan was GSE290061's three infusion-product samples, single transfer, no
retraining.

**Executed.** GSE290061 downloaded (`src/fetch_gse290061.py`, 559 MB) and built
(`src/build_gse290061.py`, 82,772 cells). The frozen pipeline — discovery HVG order, mean and
variance, PCA axes, confidence-cleaned classifier — was applied to 32,074 infusion-product
cells without retraining. The three-view scores were recomputed on the external cells to give
a training-free reference (`exp/e12_external_transfer.py`, `e12_summary.json`).

**Limit that changes the claim.** GSE290061 provides no per-cell three-state annotation, so
the endpoint is **agreement with the training-free reference (68–76%)**, not accuracy. The
manuscript says this in §2.8, §3.1 and S6; it must not be quoted as "external validation".

**Effect.** Agreement 68–76% per patient; exhausted fraction falls to 1.2–2.6% (discovery
19.3%); the margin rule flags fewer cells indeterminate externally (3.5–5.5% vs 15.7%), i.e.
it becomes quieter where transfer is least trustworthy; Mahalanobis medians 8.7–12.2 sit
between the internal 90th (8.9) and 99th (12.9) percentiles.

**Where reflected.** §2.8, §3, §3.1, §4.7, S6, `e12_summary.json`.

---

## How to read this log

The deviations fall into three kinds, and they should not be conflated:

1. **Description errors** (D-02, D-03, D-04, D-08, D-09, D-12) — the number was right, the
   sentence about it was wrong. These are the cheapest to fix and the most damaging if left,
   because they tell a reviewer that the text was not checked against the code.
2. **Method substitutions** (D-01, D-07) — the executed analysis differs from the plan.
   Both are reported with the effect on the number; neither is presented as the plan.
3. **Gaps** (D-13, D-14) — specified work not done. Listed as limitations, not deferred
   silently.

The log exists so that a reader can reconstruct which of the paper's claims are
confirmatory, which are exploratory, and which are still open. If a claim in the manuscript
cannot be traced to an entry here or to `01_prespecified_targets.md`, that claim is
unsupported.
