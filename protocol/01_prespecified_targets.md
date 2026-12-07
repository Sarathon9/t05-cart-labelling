# 01 · Pre-specified endpoints and targets

Every endpoint in Table 2 of the manuscript appears here with its target, the basis on
which the target was chosen, the observed value, and the verdict.

The **Basis** column distinguishes two kinds of target, because they carry different
weight:

- **derived** — computable from the data or from a stated tolerance before the experiment
  runs (e.g. "recover a known injection to within half of the smallest injected level").
  These are the ones that constrain a result.
- **judgement** — a value chosen because it is the smallest effect that would change a
  decision. These are defensible but not derivable, and are labelled as such rather than
  dressed up as principles.

## Table

| # | Module | Endpoint | Target | Basis | Observed | Verdict |
|---|---|---|---|---|---|---|
| 1 | Noise estimation | Incremental MAE (E(r) − E(0) vs r) | ≤ 0.05 | derived: half the smallest injected level (10%) | **0.037** | met |
| 2 | Noise estimation | Slope of increment vs r | ≥ 0.5 | derived: below this the estimator is not tracking the injection | 0.73 | met |
| 3 | Confident pruning | Δ macro-F1, cross-donor | ≥ +0.08 | judgement: the smallest gain that would change a QC release decision | **+0.010** (folds −0.003 / +0.018 / +0.014) | **not met** |
| 4 | Calibration | Expected calibration error after temperature scaling | "substantially reduced" | judgement, left qualitative at the time | 0.152 → **0.022** | met (see D-10) |
| 5 | Conformal | Empirical coverage at nominal 1 − α = 0.90 | within ±2 pp | derived: the tolerance that a 90% guarantee is worth reporting at all | 89.4% (−0.6 pp) | met (see D-02, D-03) |
| 6 | Conformal | Mean prediction-set size | ≤ 2.0 | judgement: above 2 the set stops being informative | 1.74 | met |
| 7 | OOD detection | AUROC, best of four scores | ≥ 0.80 | judgement: the conventional threshold for a usable detector | **0.747** (Mahalanobis) | **not met** |
| 8 | Donor decoupling | Donor AUROC without intervention | falsification: ≥ 0.70 would confirm a shortcut | derived: 0.70 is the level at which a shortcut changes predictions | 0.509–0.536 | hypothesis **falsified** (negative result) |
| 9 | Donor decoupling | Cross-donor ΔF1 after GRL | not worse than −0.01 | judgement | 0.513 → 0.509 (F1 0.607–0.609) | met, but see D-07 |
| 10 | Evaluation | Leakage gap, cell-level vs donor-level | report the value, no target | — | +1.6 pp (0.796 vs 0.780) | reported |

## What the misses mean

Two of ten endpoints missed. Both are reported as misses with the observed value, and
neither was replaced by a proxy endpoint. This is the part of the protocol that costs the
paper its headline: a +0.010 gain against a +0.08 target reads as a failure to whoever
reads Table 2 first.

The reason we keep the target at +0.08 rather than revise it downward is that revising it
after seeing 0.010 would make the table unreadable: a reader could no longer tell whether
the method is weak or the bar is low. The manuscript states the shortfall in the Results
(§2.4) and returns to it in the Discussion (§3.2), where the finding is reframed as
"prune-then-soften helps by about 2 pp and saturates", not as "cleaning works".

## Endpoints that were not pre-specified

Added during the work, and therefore reported as exploratory rather than confirmatory:

- the 2 × 2 factorial (soften only / prune only / both) — this is what produced the
  mechanism correction (D-01);
- the annotation-rule pruning arm (`n_votes == 1`) — a comparator, not a candidate;
- the antigen-stimulation anchor's enrichment test — the anchor itself was pre-specified
  as a directional check, the 1.06× enrichment statistic was not;
- the human audit's abstention 2 × 2 — the audit was pre-specified, the decomposition of
  its result into sensitivity/specificity was not.
