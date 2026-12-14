# Figure captions — JBI submission

**Fig. 1. Framework and gates.** (a) The four contributions (C1–C4) as one pipeline: three-view label construction, incremental noise estimation, confident pruning with soft targets, and the reliability layer. (b) The four pre-specified gates, with the two that failed marked. Every number shown is read from the result files at render time.

**Fig. 2. The label layer.** (a) Cells per sample after quality control, by compartment. (b) Pairwise agreement between the three views; the within-panel pair is fivefold higher than either cross-layer pair. (c) Fused posterior margin and the τ = 0.05 indeterminacy band. (d) Distribution of the top-two margin. (e) Indeterminate fraction across the τ grid; the dashed band is the pre-specified 15–25%. (f) Cost of leakage: cell-level versus donor-level splits.

**Fig. 3. Noise estimation and the cleaning gain.** (a) Recovered noise increment against injected noise; the dashed line is identity. (b) Macro-F1 against injected noise for hard labels and the cleaned arm. (c) Δ macro-F1 across injected noise: saturation, not dose–response. (d) Effector excess ΔEff before and after pruning, per donor. (e) Origin of removed effector cells against the baseline unstimulated fraction.

**Fig. 4. Reliability instruments.** (a) Empirical conformal coverage for donor-stratified and pooled calibration at 90% nominal. (b) Reliability diagram before and after temperature scaling. (c) Posterior of the donor variance component; VPC = 9.7%.

**Fig. 5. Two premises tested, and the boundary.** (a) State macro-F1 against donor identifiability across adaptation settings; the inset resolves the cluster at chance. (b) HSIC between representation and donor across λ. (c) Macro-F1 per held-out donor. (d) Macro-F1 across the stress grid (S0 same donor; S1 cross-donor). (e) Risk–coverage area by shift level. (f) Shift-detection AUROC for four scores; dashed line is the pre-specified 0.80.

**Fig. 6. Comparators and transfer.** (a) Δ macro-F1 against PCA with hard labels for GCE, co-teaching, the proposed arm and a Harmony embedding. (b) Predicted composition of the three external infusion products against the discovery composition. (c) Indeterminate fraction, discovery versus external. (d) Mahalanobis distance per cohort; dashed line is the internal 99th percentile.

**Supplementary Fig. S1.** Human audit. (a) Fused-label error rate by vote layer. (b) Agreement of each view with the annotator consensus. (c) Sensitivity and specificity of the margin rule against annotator hesitation.
