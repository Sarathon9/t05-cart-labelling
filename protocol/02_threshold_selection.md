# 02 · How the thresholds were fixed

Five numbers determine almost every result in the paper: τ = 0.05 (indeterminacy), the 20%
pruning budget, α = 0.1 (conformal), the noise grid 0 / 10 / 20 / 30%, and the 18-gene
panel. This file records where each came from and, where the answer is uncomfortable, says
so.

---

## τ = 0.05 — the indeterminacy threshold

**Rule.** A cell is indeterminate when the difference between the top two fused
probabilities is below τ.

**How τ was chosen.** A grid from 0.05 to 0.60 in steps of 0.05 was computed on the
full corpus before any downstream experiment, and τ was selected as the smallest value at
which the indeterminate fraction entered a pre-specified band of **15–25%**.

**What the grid actually shows.** Only the first grid point lands inside the band:

| τ | indeterminate | outside band |
|---|---|---|
| 0.05 | 15.7% | no |
| 0.10 | 29.8% | yes |
| 0.15 | 42.1% | yes |
| 0.20 | 53.0% | yes |

Because 0.05 was the lowest value on the grid, the band did not *select* τ; it merely
failed to exclude the grid minimum. A grid that had started at 0.01 might have produced a
different τ, and a band set at 20–30% would have selected 0.10 instead. The manuscript
states this in §2.2 rather than claiming the band identified τ, because the alternative —
implying that 15.7% is where the data "wanted" to be — is the exact form of post-hoc
selection this project is trying to avoid.

**What this costs.** Everything downstream inherits τ: the 15.7% headline, the coverage
target, the abstention 2 × 2. If τ had been set at 0.10, the paper would report 29.8%
indeterminacy and the abstention rule would look better against human judgement (more
cells flagged, so higher sensitivity).

**What would have been better.** Fix τ from a quantity that does not depend on the outcome
being reported — e.g. derive it from the conformal α, or from the agreement rate at which a
downstream user is indifferent — instead of from the rate it produces. This is recorded
here as a design defect, not a detail.

---

## 20% pruning budget

**Rule.** Cells whose out-of-fold self-confidence falls in the lowest quintile are removed
from training; the rest keep soft targets.

**Origin.** A round number fixed before the factorial, not tuned. The reason it matters is
that it caps the achievable gain: at 30% injected noise, 20% of cells cannot cover the
error, and this is the most likely explanation for the saturation at ~2 pp (D-01).

**Not tuned — and that is deliberate.** A budget chosen by validation performance would
make the reported gain an upper bound rather than an estimate. The consequence of leaving it
fixed is that the paper cannot say what the method does at a matched budget; that is listed
as an open item (§3.3).

---

## α = 0.1 and the conformal split

**Rule.** Nominal coverage 90%; nonconformity scores from a calibration split, thresholds
taken per donor, `q_hat = max` over the calibration donors.

**Origin.** α = 0.1 is the conventional reporting level for a set-valued predictor. The
donor-wise maximum is a conservatism device: taking the largest quantile across calibration
donors is what makes the result a transfer claim rather than a within-donor claim.

**The problem it creates.** Because calibration donors ≠ test donor, exchangeability does
not hold, so 89.4% is an empirical transfer result, not a finite-sample guarantee. The
earlier draft called it a guarantee; that claim is withdrawn (D-03).

---

## Noise grid 0 / 10 / 20 / 30%

**Rule.** Class-conditional asymmetric flips between adjacent states only
(effector↔exhaustion, exhaustion↔memory), five seeds per level.

**Origin.** Four levels spanning "clean" to "far dirtier than any real corpus", with
adjacent-state flips chosen so that injected errors are the kind an annotator would
plausibly make. A uniform flip matrix would have produced errors no annotator makes and
would overstate the achievable gain.

**Why the injection cannot test annotation-side rules.** Flips are drawn at random with
respect to the three views, so a three-vote cell is as likely to be corrupted as a one-vote
cell. Any rule that uses vote counts as a prior is therefore untestable on this benchmark —
not because the rule is wrong, but because the benchmark does not contain the structure the
rule exploits. This is why the annotation-rule arm is a comparator and not a candidate, and
it is stated in Methods 4.4.

---

## 18-gene scoring panel

**Rule.** 12 effector, 10 exhaustion, 10 memory markers, scored on z-scores; overlapping
genes are shared across panels (the manuscript lists all 32 genes).

**Origin.** Markers in common use across the CAR-T single-cell literature, fixed before
scoring, with no gene added or dropped after seeing which way a cell fell.

**Not tested for sensitivity.** No leave-one-gene-out analysis was run. Removing a single
marker would change some cells' scores and could move the 15.7%; we did not measure by how
much, and the paper does not claim robustness to panel composition.
