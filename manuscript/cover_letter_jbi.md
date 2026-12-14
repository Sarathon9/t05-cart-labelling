# Cover letter — Journal of Biomedical Informatics

14 December 2026

Dear Editors,

We submit for consideration as a Research Paper our manuscript **"Quantifying label noise and delimiting the reliability boundary of single-cell annotation in CAR-T infusion products."**

**The problem.** Single-cell transcriptomics is now a routine readout for the composition of CAR-T infusion products, and state abundances are increasingly proposed as biomarkers. Every such number rests on a label that is produced by thresholding a handful of marker genes, is never audited, and is then used both to train the classifiers that report performance and to define the truth against which that performance is scored. That circularity is not examined anywhere in this literature.

**What we did.** On a public BCMA CAR-T dataset (three healthy donors, nine libraries, 56,450 cells after quality control) we treated the label layer itself as the object of study: three scoring views at two molecular levels of abstraction, a blinded two-annotator audit of 800 cells, confident learning under controlled label injection, and a 2 × 2 factorial that separates pruning from target softening. We then built a reliability layer — temperature scaling, donor-stratified conformal prediction, variance decomposition, four shift scores — and tested it by single-shot transfer to an independent cohort (GSE290061) without retraining.

**What is new, methodologically.** Three things, and we state them as method rather than as application.

1. A definition of label uncertainty that is measurable *without a gold standard*, together with evidence that between-view disagreement is a hierarchy of abstraction rather than a gradient of quality (κ = 0.596 within the protein layer, 0.11–0.12 across layers), and an audit that shows the layers are also unequal in accuracy against a human reader (42% versus 73–79%).
2. An **incremental** formulation of noise estimation, because the estimator's raw output confounds corpus-level disagreement with error, and a factorial decomposition showing that the cleaning gain is regularisation rather than error removal: two pruning rules whose error-removal rates differ threefold yield the same gain, and neither operation works alone.
3. Evidence that a marker-based abstention rule is **not portable**: under transfer, label agreement is preserved (68–76%) while the abstention rate falls from 15.7% to 3.5–5.5%, so the alarm goes quiet exactly where it is needed. This is the failure mode a deployment would encounter, and it reframes conformal-style coverage as a property of the training distribution.

**Why JBI.** The contribution is a measurement framework with an explicit boundary, not a biological finding, and every endpoint was pre-specified with a target value before the corresponding experiment, including the two that failed and are reported as failures. We also test two defaults of the single-cell machine-learning literature rather than assuming them: generalized cross-entropy and co-teaching are compared under an identical backbone, and the premise of adversarial donor removal is tested before the remedy is applied — the premise fails (probe AUROC 0.513, one-hot probe changes F1 by −0.0003) while the remedy costs about two macro-F1 points.

**Scope and honesty.** We make no claim about clinical efficacy or toxicity, and we do not present the external cohort as accuracy validation, since it carries no per-cell three-state annotation; it is a reliability check that partly fails, and it is reported that way. scVI was not run, and the manuscript says so rather than implying a comparison that does not exist.

The manuscript is original, is not under consideration elsewhere, and all authors have approved the submission. We are submitting under the subscription model and do not require open access. Data and code are public (GEO GSE145809 and GSE290061; analysis repository referenced in the Data availability statement).

We would be glad to suggest reviewers with expertise in label-noise methods, uncertainty quantification for clinical prediction, or single-cell analytics for cell therapy products, if that would be helpful.

Yours sincerely,

Xinyan Zhang
Shanghai University of Medicine & Health Sciences, Shanghai 201318, China
2734945170@qq.com
