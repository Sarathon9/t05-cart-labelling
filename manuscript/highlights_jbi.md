# Highlights

JBI requires 3–5 bullet points, each at most 85 characters including spaces. These five are
within the limit and each maps to a numbered result in the manuscript.

- Two independent annotators agree on cell state at kappa = 0.666, not more
- Confident learning flags 19% of product-cell labels as noisy
- Cleaning lifts macro-F1 by up to +0.019 under 30% injected label noise
- Conformal abstention at 15.7% of cells locates the reliability boundary
- Strong baselines GCE and co-teaching do not reproduce the cleaning gain

Character counts: 73, 60, 70, 71, 71.

Where each comes from:

| Highlight | Manuscript location |
|---|---|
| kappa = 0.666 | §4.1, human audit; 423 of 552 cells agreed |
| 19% noisy | §4.2, confident-learning estimate on product cells |
| +0.019 at 30% noise | §4.3 and Fig. 3 |
| 15.7% abstention | §4.5, conformal abstention at tau = 0.05 |
| GCE and co-teaching | §4.7 and Fig. 6a |

Two wording notes. "kappa" is spelled out because the submission form counts characters and the
symbol is sometimes transliterated differently by the system; the manuscript itself uses kappa.
The third highlight says "up to +0.019" because the gain is +0.010 at 0% injected noise and
+0.019 at both 10% and 30%; quoting the 30% figure alone would overstate the low-noise case.
