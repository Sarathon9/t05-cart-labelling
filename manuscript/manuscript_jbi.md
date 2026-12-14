# Quantifying label noise and delimiting the reliability boundary of single-cell annotation in CAR-T infusion products

**Running head:** Label noise and reliability in CAR-T single-cell annotation

**Authors:** Guye Jin^a^, Xinyan Zhang^a,\*^

^a^ Shanghai University of Medicine & Health Sciences, Shanghai 201318, China

\* Corresponding author: Xinyan Zhang, 2734945170@qq.com

**Article type:** Research paper
**Keywords:** CAR-T products; single-cell transcriptomics; label noise; confident learning; calibration; conformal prediction; reliability

---

## Abstract

**Objective.** Cell-state labels in single-cell studies of CAR-T infusion products come from thresholding a few marker genes, are never audited, and then serve both as training signal and as ground truth. We ask whether that uncertainty is measurable without a gold standard, whether cleaning the labels improves generalisation, and whether prediction reliability can be bounded.

**Methods.** In a public dataset of BCMA-directed APRIL-CAR products from three healthy donors (nine libraries, 56,450 cells after quality control) we built labels from three views at two molecular layers, audited them with two blinded annotators on 800 cells, measured noise by confident learning under 0–30% injection, and decomposed pruning and target softening in a 2 × 2 factorial. Comparators were generalized cross-entropy, co-teaching and a Harmony embedding under an identical backbone; reliability was assessed by temperature scaling, donor-stratified conformal prediction, variance decomposition and single-shot transfer.

**Results.** Disagreement was structural: κ = 0.596 within the protein layer but 0.111–0.124 across layers, with 15.7% of cells indeterminate. The audit supported the labels (κ = 0.666; 0.870 where both annotators committed) but showed the regulon view agreeing with consensus far less often (42.2% versus 73–79%). Noise increments were recovered with a mean absolute error of 0.037; pruning raised cross-donor macro-F1 by 0.010, and the factorial traced that gain to regularisation rather than error removal. Donor identity was not identifiable (AUROC 0.513) and adversarial removal cost two points. Calibration error fell from 0.152 to 0.022, conformal coverage reached 89.4% at 90% nominal, and shift detection reached AUROC 0.747. Under transfer, label agreement held at 68–76% while the abstention rate fell from 15.7% to 3.5–5.5%.

**Conclusion.** Uncertainty here is estimable but only weakly correctable, the achievable gain is about two macro-F1 points, and reliability belongs to the training distribution rather than travelling as an alarm.

---

## 1. Introduction

Chimeric antigen receptor (CAR) T-cell therapy has changed the outlook for relapsed B-cell malignancies, and a recurring observation is that patients receiving ostensibly identical products differ sharply in response and toxicity. Because the infused product is the one component that can be manufactured, released and modified, its cellular composition has become a target for biomarker development. Single-cell RNA sequencing resolves a product into effector, exhausted and memory-like compartments cell by cell, and several studies report associations between the abundance of particular states and clinical outcome [1,2].

That literature inherits a weakness from how the data are analysed. A typical workflow assigns each cell a state by thresholding a small marker panel — granzymes for effector cells, checkpoint genes for the exhausted compartment, TCF7/LEF1/CCR7 for memory — either manually or after clustering [3]. Three consequences follow. The label is treated as an observation rather than an estimate: no confidence is attached, no alternative reading is reported, and boundary cases are absorbed into whichever class the threshold favours. Because panels and cut-offs differ between studies, state abundances are not comparable across studies. And the labels serve both to train the classifiers that report performance and to define the truth against which that performance is measured, so the reported accuracy partly measures self-consistency.

The machine-learning literature has spent a decade on exactly this structure, and the tools exist: label noise is pervasive in benchmark data [4], confident learning estimates and prunes it without clean validation data [5], temperature scaling repairs the mismatch between confidence and accuracy [6], and conformal prediction converts a score into a set-valued prediction with distribution-free coverage [7,8]. What is missing is application to CAR-T product data, where the labels are unusually fragile because the states form a continuum rather than discrete clusters.

A second assumption deserves the same scrutiny. Because products from different donors are pooled, and because donor identity behaves like a batch signal in single-cell data, it is widely held that such models learn donor-specific shortcuts and that adversarial domain adaptation is required [9]. The assumption is plausible but rarely tested: a model can be able to discriminate donors and still not use that capacity, and the two possibilities are distinguished by a probe, not by intuition.

We therefore ask three questions, each of which could fail independently. Can label uncertainty be quantified without a gold standard? Under label noise, do confident cleaning and soft-label training produce a stable generalisation gain? Can the reliability boundary be delimited, so that the model abstains where it should? We answer them on a public dataset of APRIL-CAR products directed at BCMA, with targets fixed before each experiment. The contributions are an auditable construction of the label layer (C1); an incremental formulation of noise estimation with a factorial decomposition of the cleaning gain (C2); a reliability boundary tested by transfer to an independent cohort (C3); and a negative result on donor confounding (C4). Fig. 1 shows the pipeline and the four gates that constrain it; two failed — the pruning gain fell short and shift detection did not reach 0.80.

### Statement of Significance

| Problem or Issue | What is Already Known | What this Paper Adds | Who Would Benefit |
|---|---|---|---|
| Cell-state labels in CAR-T product single-cell data are produced by thresholding marker genes, then used both to train classifiers and to score them; their uncertainty is never reported. | Label-noise methods, calibration and conformal prediction are mature in machine learning, and batch correction is routine for pooled multi-donor data. None has been applied to this label layer, and the batch-correction premise is untested here. | A measurable definition of label uncertainty from three views at two molecular layers, with a blinded human audit; a factorial showing the cleaning gain is regularisation rather than error removal; and a reliability map in which the abstention rule goes quiet, not loud, under transfer. | Laboratories releasing CAR-T products and analysts reporting cell-state composition, who need to know how much of a composition difference is annotation rather than biology. |

---

## 2. Related work

**Label noise.** Northcutt et al. showed that test-set labels carry pervasive errors that destabilise benchmarks [4] and proposed confident learning to estimate the joint distribution of given and true labels from out-of-fold predictions [5]. Two influential remedies act on the loss instead: generalized cross-entropy flattens the gradient for low-probability classes [10], and co-teaching trains two networks that exchange the small-loss cells within each batch [11]. Both derive their robustness for symmetric noise and are evaluated on benchmarks whose noise is independent of the features. Neither condition holds for marker-based cell-state labels, where confusion is concentrated along one biological axis and correlates with the expression profile itself — which is why we test these methods rather than assume their behaviour transfers.

**Uncertainty and reliability.** Calibration aligns predicted confidence with empirical accuracy [6]; conformal prediction provides set-valued output with finite-sample coverage under exchangeability [7,8]. Both rest on assumptions that are questionable here, since calibration is fitted on donors that differ from the test donor and exchangeability fails across donors. We use them because they convert an unquantified claim into a number that can be checked, and we report the deviation rather than hiding it.

**Cell-state annotation and donor structure.** Marker-panel scoring and cluster-then-annotate remain the default, with transcription-factor activity from curated regulons as a lower-abstraction alternative [12,13]. On the batch side, Harmony corrects a shared embedding for donor effects [14] and adversarial domain adaptation removes information a discriminator can recover [9], both applied by default to pooled multi-donor data. To our knowledge no study has tested the premise of the adversarial remedy in CAR-T products, or reported the cost of a correction that has nothing to remove.

---

## 3. Methods

### 3.1 Data and preprocessing

Nine public 10x Genomics 3′ libraries from three healthy donors were obtained from GEO accession GSE145809: leukapheresis material, unstimulated APRIL-CAR product directed at BCMA, and the same product after antigen-specific stimulation. Counts were read with Scanpy [15] and concatenated on the union of genes. Quality control was uniform: 200–5,000 detected genes per cell, mitochondrial reads below 15%, genes detected in at least three cells, and per-sample doublet removal with Scrublet [16]. Counts were normalised to 10⁴ per cell, log1p-transformed, and 2,000 highly variable genes (Seurat flavour) were selected once on all product cells and z-scored with a ceiling of 10; both steps are label-free but not fold-independent. The target is the 39,424 product cells; leukapheresis material serves only as the reference for the antigen anchor.

### 3.2 Three-view labels at two molecular layers

Two views read a 32-gene panel (12 effector, 10 exhaustion, 10 memory genes; Supplementary Table S2) and differ only in the summary statistic; the third reads the regulatory layer. W1 is the mean z-score of the panel genes per state, the operational definition of signature scoring. W2 is the mean binary detection rate of the same genes, `mean(1[x>0])` per state, which is insensitive to a few high-count genes and therefore more stable under the dropout that dominates 3′-end data at this depth. W3 infers transcription-factor activity with univariate linear models against the CollecTRI human network [12] as implemented in decoupleR [13], then averages the factors assigned to each state after per-factor z-scoring.

Each view's three state scores were scaled by their standard deviation and passed through a softmax; the posteriors were averaged with equal weights, renormalised, and the maximum-a-posteriori state taken as the label. The margin between the top two fused probabilities defines indeterminacy at τ = 0.05, and the full τ grid was computed before any downstream experiment (Supplementary Table S4). Because W1 and W2 share a panel, this is a two-layer design rather than three independent sources of evidence.

### 3.3 Noise injection and estimation

Synthetic noise was injected through a class-dependent asymmetric transition matrix: a fraction of cells had their label resampled from the row corresponding to the true state, with transitions weighted toward effector–exhaustion confusion (0.45 either way) and away from confusion with memory (0.05–0.15), mimicking the directions in which a marker-based reading errs. Rates were 0, 10, 20 and 30%, in all combinations with the three cross-donor folds, with fold index as the seed. Confident learning [5] was the estimator: a classifier trained out-of-fold per donor, cells ranked by out-of-fold self-confidence, and the noise rate estimated from the joint distribution of given and predicted labels. Because the estimator returns total noise, the endpoint is the increment E(r) − E(0), whose slope against r was fitted across donors and rates.

### 3.4 Pruning, softening and the factorial

The reported arm retained the 80% of training cells with the highest out-of-fold self-confidence, with soft targets for the retained cells (the out-of-fold posterior, renormalised over the retained set); hard-label training on the identical backbone was the comparator, as was a random 10% relabelling control. Backbone: three fully connected layers (256, 128, 64) with batch normalisation, ReLU and dropout 0.3; Adam at 1e-3; batch size 512; 100 epochs in the label-noise experiments and 70 in the stress grid.

The factorial crossed two pruning rules with two target types. The first discarded the lowest 20% by out-of-fold self-confidence. The second ranked by annotation-side agreement — `n_votes`, the number of views whose call equals the fused label — and discarded the one-vote layer (13.6% of the corpus); a third arm used the same ranking with a margin tie-break to remove exactly 20%, so that rule and budget varied separately. Targets were the observed (possibly injected) label or the out-of-fold posterior over retained cells. Because injection is independent of the views, `n_votes` carries no information about which cells were flipped — a limit of the synthetic benchmark, not of the rule. Removal recall and precision were computed for every arm and are undefined at zero noise.

The anchor uses paired stimulated and unstimulated products: the change in effector fraction between conditions (ΔEff) before and after pruning, and a one-sided binomial test of enrichment of unstimulated origin among removed effector cells.

### 3.5 Comparators

Generalized cross-entropy (GCE) used the same backbone with the loss (1 − p_y^q)/q at q = 0.7 in place of cross-entropy [10]. Co-teaching used two independently initialised backbones; for ten epochs each was trained on all cells with the standard loss, and thereafter each selected, within every batch, the 80% of cells with the lowest cross-entropy under its own predictions to update the other [11]. Harmony correction was applied with harmonypy 0.2.0 to the 50-dimensional PCA embedding, with donor as batch key and 20 clustering iterations, followed by re-standardisation [14]; harmonypy has no out-of-sample transform, so the correction is transductive over all product cells. All comparators reused the same folds, injected labels, feature dimension, batch size and epoch budget.

### 3.6 Donor probes

A gradient-reversal layer [9] was inserted between the penultimate layer and a donor classifier, with strengths λ ∈ {0, 0.2, 1.0}; λ = 0 is the critical control, retaining the branch and its capacity cost while removing the reversal. Residual donor information was measured by HSIC [17] and donor identifiability by a logistic probe on the representation, evaluated on the held-out donor (AUROC). The one-hot probe supplied donor identity as an additional input feature.

### 3.7 Calibration, conformal prediction and variance decomposition

Probabilities were calibrated by temperature scaling [6], with a single temperature fitted by minimising negative log-likelihood on a calibration half of the two training donors, never on the test donor, and evaluated by expected calibration error (15 equal-width bins).

Mondrian (donor-stratified) split conformal prediction [7] was applied at α = 0.1. In each fold the two training donors were split into a fitting half and a calibration half; nonconformity scores (one minus the probability assigned to the true class) were computed there, a quantile was taken per donor, and the maximum of those quantiles used. A single pooled quantile served as comparator. Because calibration and test donors differ, exchangeability does not hold and the coverage is an empirical transfer result rather than a finite-sample guarantee.

The variance partition coefficient comes from a hierarchical model on the logit scale, logit = **z**·W + α + u_donor with u ~ N(0, σ_u²), fitted by variational inference in NumPyro; VPC = σ_u²/(σ_u² + π²/3).

### 3.8 Stress grid and external cohort

The grid crosses four injected-noise levels with two shift levels, S0 (same donor) and S1 (cross-donor), giving eight constructable cells; S2–S5 are reported as unavailable rather than approximated. For each cell we recorded macro-F1, four shift scores (maximum softmax probability, energy, Mahalanobis distance on the penultimate layer, k-nearest-neighbour distance), the risk–coverage area and F1 at 60% coverage. The failure criterion was macro-F1 below 0.60.

GSE290061, an independent BCMA CAR-T study, comprises eleven 10x libraries from three patients, of which the three infusion-product libraries were used (40,724 cells before quality control). Cells were filtered with the same thresholds but without doublet removal, because the study does not supply the per-sample structure needed to run Scrublet comparably, then normalised and log-transformed. Of the 2,000 discovery highly variable genes, 1,390 were present and projected onto the discovery PCA axes after standardisation with discovery parameters and clipping at ±10. The classifier was trained once on all 31,539 confidence-cleaned discovery product cells and applied without any external label; three-view scores were recomputed on external cells, giving a training-free reference. Because GSE290061 has no per-cell three-state annotation, this measures transfer reliability, not accuracy.

### 3.9 Human audit and statistics

The audit sample was stratified by `n_votes` (200, 420 and 180 cells from the one-, two- and three-vote layers, plus 40 repeats under different identifiers), drawn without replacement from all 56,450 post-quality-control cells and fixed before annotation. Both annotators are authors of this work. They worked independently in separate sessions, blinded to each other's labels, to all view-level and fused labels, and to every model output; each saw only the z-scored expression of the 18 protein-layer markers, in fixed order, with no identifier, donor, condition or label. The decision rule, written to a rule card beforehand, required effector, exhausted, memory or uncertain with a stated procedure for conflicting markers. Repeats were placed at different positions and left unmarked; one annotator labelled all 40 identically (κ = 1.000), which we treat as evidence that the rule card is unambiguous rather than as evidence of correctness.

Agreement was computed on the 800 unique cells, with repeats excluded from inter-annotator statistics. κ is reported over four categories (uncertain as a category) and over three after excluding uncertain calls; intervals are cell-level bootstrap (2,000 resamples). Comparison with the label layer uses the 320 product cells on which both annotators committed and agreed. The abstention analysis reweights to population vote-layer proportions (13.6%, 51.7%, 34.7%). Donor-level results are reported per fold: with three donors, an interval from resampling clusters would understate uncertainty. Every endpoint in Table 1 was fixed before its experiment; misses are reported as misses.

---

## 4. Results

### 4.1 The labels carry structural, measurable uncertainty

The data contain 57,612 cells and 32,739 genes and no labels of any kind. Unified quality control retains 56,450 cells (98.0%) and 20,292 genes, within 0.1% of the 57,676 reported for the original study [1]; the difference is a slightly more permissive low-expression filter there. Composition is in Supplementary Table S1. Two properties shape what follows: the dataset is product-side, with populations that are 99.6–99.7% T cells, so annotation is a three-way problem within T cells without the crutch of unambiguous lineages; and the donors are healthy, so their T cells are less differentiated and less exhausted than those of pretreated patients, which matters for the size of any cleaning gain.

The disagreement between views is structural rather than careless (Fig. 2a,b). W1 and W2 agree substantially (κ = 0.596; per donor 0.581, 0.594, 0.592), as two readings of the same genes should. W1 and W3 agree at κ = 0.124 and W2 and W3 at 0.111, an order of magnitude lower and consistent across donors (0.146, 0.125, 0.084); all three concur on 32.1% of cells. The fivefold gap between views that share a panel and views that do not means the disagreement comes from asking different questions of the same cell. If it reflected error, the remedy would be to adopt the better view; because it reflects a difference in construct, there is no fact of the matter within the data and picking a winner would be arbitrary.

At τ = 0.05, 15.7% of cells are formally indeterminate (Fig. 2c), rising to 29.8% at τ = 0.10 and 42.1% at 0.15 (Fig. 2d,e). We pre-specified 15–25%, and τ = 0.05, the smallest value on the grid, is the only one inside it. We flag rather than present this as validation: the band did not constrain τ, it merely failed to exclude it. Among determinate cells the fused labels are 33.1% effector, 19.3% exhausted and 47.6% memory, in line with published healthy-donor products. A sixth of the corpus cannot be assigned a state with confidence, and any pipeline reporting one label per cell silently decides those cases by tie-break. Cell-level random splits inflate macro-F1 from 0.780 to 0.796 for a purely donor-level reason, so all results below are leave-one-donor-out (Fig. 2f).

Measuring the labels against each other cannot separate a difference of construct from a shared error, so we audited them against two blinded annotators. On the 552 product cells, inter-annotator κ across four categories is 0.666 (95% CI 0.615–0.712; observed agreement 0.766), 0.708 on the full sample, and 0.870 (0.817–0.917) on the 345 cells where both annotators committed: the residual disagreement is mostly about whether to call a cell at all, not which state to choose. Restricting to the 320 cells where both committed and agreed, the fused label matches their consensus on 77.8% (three-class κ = 0.614), W1 on 79.1%, W2 on 72.8% and W3 on 42.2% (Fig. S1). Within that subset the fused label's error rate falls steeply across vote layers — 54.8% on the 62 one-vote cells, 16.0% on the 162 two-vote cells, 11.5% on the 96 three-vote cells — so agreement among views does carry information about correctness.

Two things follow. On cells a human is willing to call, the construction is right about four times in five, which is the external validation the framework otherwise lacks. But the views are not equally accurate against a reader: the regulon layer agrees barely half as often as the protein layer, so the fivefold κ gap is a hierarchy of abstraction and of accuracy at once. Since the annotators read the same markers, this does not settle the construct; it establishes that our labels track a careful marker-based reader, and that the regulon view would not.

### 4.2 Label noise is measurable in increments, and only in increments

Applied naively, confident learning returns 0.281 on data with no injected noise. That figure is not annotator error; it is the irreducible disagreement among the three views, a property of the biology. Reporting it as "28% of labels are wrong" would be a category error. We therefore recast the endpoint: what matters is the recovery of the increment E(r) − E(0) against r, which across four injection levels and three donors is recovered with a mean absolute error of 0.037 (maximum 0.082), a slope of 0.73, an intercept of 0.004 and R² = 0.997 (Fig. 3a, Table 1). The sub-unity slope is informative rather than defective: confident learning ranks cells by the model's own confidence, whereas injection resamples labels through a fixed matrix independent of that ranking, so errors landing on cells the model already finds ambiguous are partly absorbed into the baseline. The estimator is thus a reliable relative instrument — it will order two datasets correctly and track a change in noise — but not an absolute one.

### 4.3 Pruning helps modestly, and not by removing errors

The gain is real and small: Δ macro-F1 = +0.010 at zero injected noise, with per-donor values of −0.003, +0.018 and +0.014 (Fig. 3b). The first fold is a null result rather than a loss and the effect is carried by the other two; a repeat run of the identical configuration gave +0.012 with the same ordering, so we report 0.010–0.012 across runs, with the fold-to-fold span rather than a bootstrap interval as the expression of uncertainty. The pre-specified target was +0.08, so this endpoint is not met and we do not reframe it. Three observations bear on the shortfall.

First, the gain saturates rather than growing with noise: at 0, 10, 20 and 30% injection the same arm gives +0.010, +0.019, +0.018 and +0.020 (Fig. 3c). An earlier version reported a dose–response rising to 2.9 points at 30%; that curve came from a single run and does not replicate. The mechanism is a budget constraint — pruning is fixed at 20% of cells, so once the bottom fifth is entirely noise there is no budget left and additional noise is retained. The consequence is a ceiling, not a trend: on a noisier corpus the pipeline should gain about two points, and no more.

Second, the gain is not denoising, although we had assumed it was. Softening without pruning is harmful at every level (−0.000, −0.003, −0.004, −0.006); pruning without softening helps at low noise and fades to nothing (+0.010, +0.012, +0.009, +0.000); together they give the reported gain. Neither works alone, which is consistent with regularisation rather than cleaning. The decisive comparison is with the annotation-side rule: pruning the one-vote layer and softening the remainder gives +0.009, +0.019, +0.019, +0.018, indistinguishable from the confidence arm, even though the rules select largely different cells (about a quarter overlap) and the confidence rule removes 3.3 times more injected errors (recall 0.62 against 0.13 at 10% noise). A threefold difference in error removal with no difference in outcome means error removal is not the mechanism. The annotation-side rule is also worse on the un-injected corpus (−0.004), because the one-vote layer is still 45% correct and enriched for exhausted cells (32.4% against 17.5% corpus-wide): the layer where errors concentrate is not the layer worth discarding.

Third, pruning must not delete signal, which requires a check independent of the labels. Antigen stimulation supplies one, since a genuine effector response must be stronger in the stimulated product of the same donor. The effector excess ΔEff rises from 0.139 to 0.164 in donor 1 and from 0.071 to 0.096 in donor 2, and is unchanged in donor 3 (0.075 to 0.074), so the contrast is preserved or amplified in two of three donors (Fig. 3d). Among removed effector cells 42.3% are unstimulated against a baseline of 40.0%, an enrichment of 1.06× (one-sided binomial p = 4.6 × 10⁻³; Fig. 3e). The effect is small and we do not oversell it: pruning preferentially discards cells whose activation signature is not corroborated by the stimulation context, precisely the population a threshold-based annotator would also hesitate over.

### 4.4 Only the proposed arm helps at every noise level

A two-point gain is only interpretable against the methods a reviewer would have used instead, so we repeated the cross-donor experiment with three external approaches under identical backbone, folds, seeds, feature dimension and classifier, varying only the component under test (Table 2). GCE is almost inert: +0.003 at 0, 10 and 20% noise and −0.004 at 30%. Its robustness is derived for symmetric noise under a convex loss, whereas our injection is asymmetric and concentrated along the effector–exhaustion axis, so clipping does not isolate the corrupted cells. Co-teaching helps in the middle of the range (+0.017 at 10%, +0.015 at 20%) and returns to baseline at both ends, since its cross-selection assumes the cells both networks agree on are clean. Our arm is the only one that improves at every level (+0.010, +0.019, +0.018, +0.019), which is the saturation signature of Section 4.3 rather than a dose–response.

The representation comparison is the more informative negative result (Fig. 6a). Harmony-corrected features lose 1.7 points at zero noise and 1.0 point at 20% relative to PCA, which is what Section 4.5 predicts: donor identity is not linearly recoverable, so there is little batch structure to remove and the correction mainly rotates the embedding away from the state axis.

### 4.5 Donor confounding is absent, and removing it costs accuracy

The received view is that pooled multi-donor data teach classifiers donor identity instead of cell state, and that an adversarial branch is needed. We tested the premise first. Training on two donors and testing on the third, a probe predicting donor from the learned representation achieves AUROC 0.509–0.536 across folds (mean 0.513), i.e. chance (Fig. 5a). Adding a gradient-reversal branch at three strengths does not change this and does change the accuracy: macro-F1 falls from 0.632 to 0.609 at λ = 0, 0.608 at λ = 0.2 and 0.607 at λ = 1.0, while donor AUROC moves 0.513, 0.536, 0.509 without a monotone trend and HSIC stays at 0.0036–0.0041 (Fig. 5a–c). The loss thus comes from the extra branch, not from the reversal: a head that consumes capacity and injects gradient noise costs about two points whether or not it works. The decisive test is a one-hot probe: if the model can represent donor identity but does not use it, supplying it explicitly should change nothing, and indeed separability reaches 0.998 while cross-donor F1 changes by −0.0003.

We are careful about what this licenses. It is a negative result on three donors of one product, and the protective mechanism is probably mundane: the populations are 99.6% T cells, so the remaining between-donor variance is largely state variance, and technical structure has been absorbed by quality control and feature selection. In datasets with mixed lineages the shortcut may well exist. What we can say is that the default remedy should not be applied before the premise is tested, because it has a measurable cost and, here, no measurable benefit.

### 4.6 Prediction reliability can be bounded

Three instruments state, per cell, how much the prediction should be trusted. Temperature scaling addresses overconfidence: expected calibration error is 0.152 averaged over the three held-out donors (0.128, 0.161, 0.167), and a single temperature of 2.1, fitted on a calibration split of the training donors, reduces it to 0.022 (0.026, 0.014, 0.025) — a sevenfold reduction with one parameter and no change in accuracy (Fig. 4b).

Split conformal prediction addresses the decision, stratified by donor rather than by class: within each fold the two training donors are divided into a fitting and a calibration half, a quantile of the nonconformity score is taken per donor there, and the larger is used. At α = 0.1 this yields coverage of 89.4% against a nominal 90%, a deviation of −0.6 points, smaller than the −0.9 from a single pooled threshold, with mean set size 1.74 against 1.73 (Fig. 4a). The interpretation needs care, because this is where the guarantee is weaker than it appears: calibration cells come from two donors and test cells from a third, so exchangeability does not hold across the fold, and 89.4% is a transfer check rather than a theorem; a donor from a different manufacturing process would not inherit it. What the set formulation buys in practice is a rule needing no threshold tuning: a cell whose set holds two states is one the pipeline declines to commit on.

Variance decomposition quantifies the donor term. A hierarchical model with a donor random effect on the logit scale gives σ_u = 0.583 and a variance partition coefficient of 9.7% (95% credible interval 3.8–20.6%; Fig. 4c): small enough to explain why the adversarial intervention had nothing to remove, large enough to justify never pooling donors without holding one out at evaluation.

### 4.7 The boundary is a property of the training distribution

Only two shift levels are constructable here: S0, same donor, and S1, cross-donor; the cross-GEO, cross-product, cross-platform and cross-species levels are marked unavailable rather than approximated. Within that region, macro-F1 declines from 0.649 to 0.620 under S0 and from 0.625 to 0.597 under S1 as noise rises from 0 to 30%, and F1 at 60% coverage falls from 0.729 to 0.689 and from 0.706 to 0.664 (Fig. 5d,e). Of the eight cells, exactly one exceeds our failure criterion — cross-donor at 30% noise — placing the operational boundary at roughly a quarter of labels wrong before the pipeline should be trusted for a new donor.

Shift detection is the weakest link. Mahalanobis distance on the penultimate layer reaches AUROC 0.653, 0.811 and 0.776 across folds (mean 0.747), while maximum softmax probability and the energy score oscillate between 0.41 and 0.61, at or below chance on some folds, and k-nearest-neighbour distance lies between at 0.50–0.67 (Fig. 5f). Against a pre-specified threshold of 0.80 only Mahalanobis comes close, and its variance across folds is large. With three donors a held-out donor is a mild shift, the hardest case for a detector, which is why we test the boundary outside the discovery data.

**Transfer to an independent cohort.** The three infusion-product libraries of GSE290061 (32,074 cells after quality control) were processed without retraining. Transferred predictions agree with the training-free three-view labels on 68–76% of cells per patient, in the same range as the human-consensus agreement of the discovery labels (77.8%), so the label construct travels (Fig. 6b). The predicted composition does not: exhausted cells fall to 1.2–2.6% against 19.3% among determinate discovery cells. Some of this is biology, but a seven- to sixteen-fold drop is larger than the discovery contrast supports, and we read it as a moved decision boundary rather than a finding about the product.

The reliability layer behaves worse. On external cells the model is *more* confident than at home: the fraction flagged indeterminate by the margin rule falls from 15.7% to 3.5–5.5% (Fig. 6c), and mean confidence rises to 0.74–0.80. A margin calibrated on the discovery donors therefore does not transfer as an alarm; it becomes quieter exactly where predictions are least trustworthy. Mahalanobis distance does flag the cohort — external medians of 8.7–12.2 lie between the 90th and 99th percentiles of the internal distribution (6.5 median, 8.9 and 12.9; Fig. 6d) — but a distance is a cohort-level flag, not a per-cell rule. The threshold is a property of the training distribution and must be recalibrated on the target cohort. We report the transfer as a reliability check that partly fails, not as external validation of accuracy.

The audit tests the abstention rule directly, and there the result is less comfortable. Reweighting to population vote-layer proportions, the annotators called 17.9% of product cells indeterminate against the 15.7% flagged by τ = 0.05, yet the rule flagged only 20.2% of those cells while leaving 85.6% of the cells both annotators were confident about unflagged (Fig. S1c). The two measure different quantities: the margin is narrow when the fused posterior is split, whereas a human hesitates when the markers themselves conflict. Where both annotators commit and agree the fused label is nevertheless right 80.3% of the time, so the low sensitivity reflects a mis-specified notion of uncertainty rather than bad labels.

---

## 5. Discussion

The argument is narrow and, we hope, durable: in CAR-T product single-cell data the cell-state label is an estimate with measurable uncertainty, that uncertainty is structural rather than clerical, and both its size and the reliability of models trained on it can be reported.

The most consequential finding is the shape of the disagreement. A κ of 0.596 between two readings of one panel and 0.11–0.12 between either and a regulon-based reading is not a quality gradient but a fivefold gap produced by changing the level of abstraction. When authors report that annotations "agree well with published markers" they are reporting agreement within the protein layer, which says little about whether the label tracks the regulatory state that determines what the cell will do. Conversely a low between-layer agreement need not mean a layer is wrong; it may mean the construct is operationalised differently, in which case one carries both readings forward rather than arbitrating.

The audit qualifies this in both directions. The label layer is better than the between-view κ implied: where two annotators commit, they reach the state by the same route our protein views take, and the fused label is right four times in five. But the layers are not equal witnesses: against the same consensus the regulon view agrees at 42% against 73–79% for the protein views, so the fused label is in effect a protein-layer label with a regulatory dissent attached. We keep the regulon view because the disagreement is the quantity under study.

The audit also separates two uncertainties the framework had treated as one. Human readers call 17.9% of cells indeterminate, close to our 15.7%, but the overlap is small: the margin rule finds only 20% of the cells the annotators hesitated over. The numbers agree in magnitude and disagree in membership — the posterior's internal split versus the markers' conflict — and only the second is what an annotator means by "I am not sure". A boundary built on the margin is a statement about the model, not the biology.

The interpretation of the cleaning gain changes how such gains should be reported. A pruning gain is normally read as a measure of the label error removed, and our factorial makes that reading unavailable: two rules that agree on only a quarter of the cells they discard, and whose error-removal rates differ threefold, produce the same gain, while either operation alone produces none. What the pair does is regularise, and the size of the gain is insensitive to which cells are removed and saturates once injected noise exceeds the corpus's natural disagreement — a budget-limited effect, not an error-removal one. For a laboratory deploying this pipeline, the honest expectation is a gain of roughly this size, not a larger one.

Two comparisons discipline how this is described. Against GCE and co-teaching our arm is the only one that helps at every level; against a Harmony embedding it is cheaper as well as better, since the correction loses one to two points where there is no donor structure to remove.

The negative result on donor confounding is the one we expect to be contested, so we state its scope. We do not claim that adversarial domain adaptation is useless in single-cell analysis, only that in this dataset the premise fails. When a premise fails, the intervention's cost becomes the only measurable effect, and here that cost is about two macro-F1 points. The lesson is procedural: test the shortcut before removing it, since a one-hot probe costs minutes and a branch costs accuracy even when the gradient is not reversed.

The external cohort is where the claims are weakest, and it fails in an informative direction. The label construct transfers, since agreement in the target cohort matches human-consensus agreement at home; the composition and the alarm do not. A distance score detects the shift at cohort level, but per-cell abstention needs recalibration, so the boundary in Section 4.7 is a boundary for the training distribution: a deployment on a new manufacturing process must re-derive it.

### 5.1 Limitations

The donors are healthy, so their T cells are less differentiated and less exhausted than those of pretreated patients; both baseline noise and the pruning gain are probably underestimated clinically, and no conclusion here bears on efficacy or toxicity. Three donors are three folds, so every donor-level result is reported individually and the credible interval on the variance partition coefficient expresses that limit directly. One product, one target, one partly untested external cohort: cross-product comparison is impossible and those grid cells are marked unavailable, while GSE290061 supplies no per-cell three-state annotation and its patients differ from our healthy donors, so the composition shift confounds a moved boundary with biology. The audit is small and its reference is not independent — both annotators used the same 18 markers the protein views score, so their consensus establishes agreement with a careful marker-based reading rather than correctness, and the 129 product-cell disagreements were not adjudicated by a third reader. Cleaning was tested at one budget and one backbone, so the saturation follows from that budget rather than a measured optimum. Finally, scVI [18] was not run; the representation-level comparator is Harmony, and we make no claim about generative integration.

---

## 6. Conclusion

Cell-state labels in CAR-T product single-cell data carry uncertainty that is structural, measurable without a gold standard, and only weakly correctable: the achievable cleaning gain is about two macro-F1 points and comes from regularisation rather than from removing errors. Reliability can be bounded with calibrated probabilities and donor-stratified conformal prediction, but the bound belongs to the training distribution — under transfer the abstention rule lost most of its alarms exactly where they were needed. Two defaults do not survive testing: adversarial donor removal costs accuracy where no shortcut exists, and single-label-per-cell reporting silently decides a sixth of the corpus. Composition analyses should report the label construct, its measured uncertainty, and the coverage at which the claim holds.

---

## Declarations

**CRediT authorship contribution statement.** Guye Jin: Conceptualization, Data curation, Formal analysis, Investigation, Methodology, Software, Validation, Visualization, Writing – original draft. Xinyan Zhang: Conceptualization, Project administration, Supervision, Writing – review & editing.

**Funding.** This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

**Competing interests.** The authors declare no competing interests.

**Ethics.** Both datasets are previously published and publicly available; no new human subjects data were generated. The human audit used de-identified public data and required no ethics approval under institutional policy; annotators are acknowledged by role rather than identity in the audit record.

**Generative AI statement.** During the preparation of this work the authors used an AI assistant based on a large language model (WorkBuddy) to draft and revise the manuscript and to write and debug the analysis code. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.

**Data and code availability.** GSE145809 and GSE290061 are public under NCBI GEO. Analysis code, the pre-specified target definitions, the frozen data splits, the blinded annotation sheets and the per-fold result files from which every figure and table is generated are archived at https://github.com/Sarathon9/t05-cart-labelling under the immutable tag v1.0.1 (MIT licence for the code). Splits are published as cell-level indices rather than as a processed matrix, so that a reader who downloads the same GEO series can reconstruct the exact training and test sets without transferring 1.8 GB.

---

## References

1. J.A. Fraietta, et al., Determinants of response and resistance to CD19 chimeric antigen receptor (CAR) T cell therapy of chronic lymphocytic leukemia, Nat. Med. 24 (2018) 563–571. https://doi.org/10.1038/s41591-018-0010-1
2. Q. Deng, et al., Characteristics of anti-CD19 CAR T cell infusion products associated with efficacy and toxicity in patients with large B cell lymphomas, Nat. Med. 26 (2020) 1878–1887. https://doi.org/10.1038/s41591-020-1061-7
3. M. Sade-Feldman, et al., Defining T cell states associated with response to checkpoint immunotherapy in melanoma, Cell 175 (2018) 998–1013.e20. https://doi.org/10.1016/j.cell.2018.10.038
4. C.G. Northcutt, A. Athalye, J. Mueller, Pervasive label errors in test sets destabilize machine learning benchmarks, in: NeurIPS Datasets and Benchmarks Track, 2021. arXiv:2103.14749
5. C.G. Northcutt, J. Lu, I.L. Chuang, Confident learning: estimating uncertainty in dataset labels, J. Artif. Intell. Res. 70 (2021) 1373–1411. https://doi.org/10.1613/jair.1.12125
6. C. Guo, G. Pleiss, Y. Sun, K.Q. Weinberger, On calibration of modern neural networks, in: Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70, 2017, pp. 1321–1330.
7. V. Vovk, A. Gammerman, G. Shafer, Algorithmic Learning in a Random World, Springer, New York, 2005.
8. A.N. Angelopoulos, S. Bates, A gentle introduction to conformal prediction and distribution-free uncertainty quantification, arXiv:2107.07511, 2021.
9. Y. Ganin, et al., Domain-adversarial training of neural networks, J. Mach. Learn. Res. 17 (2016) 1–35.
10. Z. Zhang, M.R. Sabuncu, Generalized cross entropy loss for training deep neural networks with noisy labels, in: Advances in Neural Information Processing Systems (NeurIPS) 31, 2018, pp. 8779–8789.
11. B. Han, et al., Co-teaching: robust training of deep neural networks with extremely noisy labels, in: Advances in Neural Information Processing Systems (NeurIPS) 31, 2018, pp. 8527–8537.
12. S. Müller-Dott, et al., Expanding the coverage of regulons from high-confidence prior knowledge for accurate estimation of transcription factor activities, Nucleic Acids Res. 51 (2023) 10934–10949. https://doi.org/10.1093/nar/gkad841
13. P. Badia-i-Mompel, et al., decoupleR: ensemble of computational methods to infer biological activities from omics data, Bioinform. Adv. 2 (2022) vbac016. https://doi.org/10.1093/bioadv/vbac016
14. I. Korsunsky, et al., Fast, sensitive and accurate integration of single-cell data with Harmony, Nat. Methods 16 (2019) 1289–1296. https://doi.org/10.1038/s41592-019-0619-0
15. F.A. Wolf, P. Angerer, F.J. Theis, SCANPY: large-scale single-cell gene expression data analysis, Genome Biol. 19 (2018) 15. https://doi.org/10.1186/s13059-017-1382-0
16. S.L. Wolock, R. Lopez, A.M. Klein, Scrublet: computational identification of cell doublets in single-cell transcriptomic data, Cell Syst. 8 (2019) 281–291.e9. https://doi.org/10.1016/j.cels.2018.11.005
17. A. Gretton, et al., Measuring statistical dependence with Hilbert–Schmidt norms, in: Algorithmic Learning Theory (ALT), LNCS 3734, Springer, 2005, pp. 63–77. https://doi.org/10.1007/11564089_7
18. R. Lopez, J. Regier, M.B. Cole, M.I. Jordan, N. Yosef, Deep generative modeling for single-cell transcriptomics, Nat. Methods 15 (2018) 1053–1058. https://doi.org/10.1038/s41592-018-0229-2

---

## Figure captions

**Fig. 1. Framework and gates.** (a) The four contributions (C1–C4) as one pipeline: three-view label construction, incremental noise estimation, confident pruning with soft targets, and the reliability layer. (b) The four pre-specified gates, with the two that failed marked. Every number shown is read from the result files at render time.

**Fig. 2. The label layer.** (a) Cells per sample after quality control, by compartment. (b) Pairwise agreement between the three views; the within-panel pair is fivefold higher than either cross-layer pair. (c) Fused posterior margin and the τ = 0.05 indeterminacy band. (d) Distribution of the top-two margin. (e) Indeterminate fraction across the τ grid; the dashed band is the pre-specified 15–25%. (f) Cost of leakage: cell-level versus donor-level splits.

**Fig. 3. Noise estimation and the cleaning gain.** (a) Recovered noise increment against injected noise; the dashed line is identity. (b) Macro-F1 against injected noise for hard labels and the cleaned arm. (c) Δ macro-F1 across injected noise: saturation, not dose–response. (d) Effector excess ΔEff before and after pruning, per donor. (e) Origin of removed effector cells against the baseline unstimulated fraction.

**Fig. 4. Reliability instruments.** (a) Empirical conformal coverage for donor-stratified and pooled calibration at 90% nominal. (b) Reliability diagram before and after temperature scaling. (c) Posterior of the donor variance component; VPC = 9.7%.

**Fig. 5. Two premises tested, and the boundary.** (a) State macro-F1 against donor identifiability across adaptation settings; the inset resolves the cluster at chance. (b) HSIC between representation and donor across λ. (c) Macro-F1 per held-out donor. (d) Macro-F1 across the stress grid (S0 same donor; S1 cross-donor). (e) Risk–coverage area by shift level. (f) Shift-detection AUROC for four scores; dashed line is the pre-specified 0.80.

**Fig. 6. Comparators and transfer.** (a) Δ macro-F1 against PCA with hard labels for GCE, co-teaching, the proposed arm and a Harmony embedding. (b) Predicted composition of the three external infusion products against the discovery composition. (c) Indeterminate fraction, discovery versus external. (d) Mahalanobis distance per cohort; dashed line is the internal 99th percentile.

**Supplementary Fig. S1.** Human audit. (a) Fused-label error rate by vote layer. (b) Agreement of each view with the annotator consensus. (c) Sensitivity and specificity of the margin rule against annotator hesitation.

## Tables

**Table 1. Pre-specified targets and observed results.**

| Module | Endpoint | Pre-specified target | Observed | Verdict |
|---|---|---|---|---|
| Noise estimation | Incremental MAE | ≤ 0.05 | 0.037 | Met |
| Confident pruning | Δ macro-F1 (cross-donor) | +0.08 | +0.010 (folds −0.003 to +0.018) | Not met |
| Calibration | Expected calibration error | Significant reduction | 0.152 → 0.022 | Met |
| Conformal prediction | Coverage at 90% nominal | 90% | 89.4% (deviation −0.6%) | Met |
| Distribution shift | OOD AUROC | ≥ 0.80 | 0.747 (Mahalanobis) | Not met |
| Donor decoupling | Reduction in donor identifiability | Significant | Unchanged, 0.509–0.536 (chance) | Null |

**Table 2. Comparison with state-of-the-art label handling and representation.** Macro-F1 is the three-fold cross-donor mean; each column is an injected-noise level. Harmony was run at two levels only to bound compute cost; n.a. marks levels not run.

| Method | 0% | 10% | 20% | 30% |
|---|---|---|---|---|
| PCA + hard labels (reference) | 0.620 | 0.609 | 0.598 | 0.583 |
| PCA + GCE (q = 0.7) | 0.623 | 0.612 | 0.601 | 0.580 |
| PCA + co-teaching | 0.622 | 0.626 | 0.613 | 0.585 |
| PCA + confidence pruning + softening (ours) | **0.629** | **0.628** | **0.616** | **0.603** |
| Harmony + hard labels | 0.603 | n.a. | 0.588 | n.a. |
