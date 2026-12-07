# Protocol records

Three records that a reviewer needs in order to judge whether the reported numbers were
chosen after the fact:

| File | What it fixes |
|---|---|
| `01_prespecified_targets.md` | Every endpoint's target value and whether it was met |
| `02_threshold_selection.md` | How τ, the pruning budget, α, and the noise grid were fixed |
| `03_deviation_log.md` | Every place where the executed analysis departs from what was specified, and why |

## Status of these records — read this before citing them

They were **assembled from the result files and the project's planning notes after the
experiments had run**, not written and frozen beforehand. They are therefore a faithful
record of *what was specified*, but they carry no timestamp that would prove it. The
first timestamped artefact in this repository is the initial commit of `data/splits/`
(2026-12-07); everything before that is reconstruction.

We state this plainly because the alternative — presenting a reconstructed protocol as a
pre-registration — would be worse than the weakness it hides. A reviewer who asks "where
is the timestamp" should get this paragraph, not an excuse.

Two things follow, and both are applied throughout the manuscript:

1. Any target that was met is reported as met, but never as evidence that the target was
   set independently of the result.
2. Any place where the executed analysis differs from the specification is listed in
   `03_deviation_log.md` with its effect on the reported number. The log is deliberately
   longer than a reader would like.

## Related

- Manuscript §4.8 (pre-specification) and §4.9 (reproducibility) are the text versions of
  `01` and `03`.
- Table 2 of the manuscript is generated from `01`; if the two disagree, the table is wrong.
- `data/splits/README.md` explains the frozen index that makes every fold reproducible.
