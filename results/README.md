# results

Tables and figures for the manuscript. Everything here is a **copy** of a run
artifact, kept in git so the paper can be edited without re-running anything. The
authoritative version is always the run directory named below.

Regenerate the lot with `bash scripts/reproduce.sh cpu`.

## Tables

| File | Paper | Produced by |
|---|---|---|
| `tables/table2_accuracy.csv` | Table 2, registration error | run `table2-legacy-checkpoints` |
| `tables/error_curves.csv` | data behind Figure 2 and Table 4 | run `table2-legacy-checkpoints` |
| `tables/table4_significance.csv` | Table 4, paired tests (E1.1) | run `stats-uno` |
| `tables/table5_robustness_per_operator.csv` | Table 5, response of each operator (E1.2) | run `robustness-stored` |
| `tables/table5_robustness_difference.csv` | Figure 3, FEM minus U-NO | run `robustness-stored` |
| `tables/severity.csv` | `c`, `c'`, `alpha(k)` per family | run `severity-all` |
| `tables/table6_runtime_cpu.csv` | Table 6, cost per registration (E1.3) | run `runtime-cpu` |

## Figures

`figures/` holds a PDF (for the manuscript) and a PNG (for quick viewing) of each.
PDFs are tracked; PNGs are not.

| File | Paper |
|---|---|
| `points` | Figure 1, the three landmark categories |
| `error_curves` | Figure 2, per-frame error, FEM against U-NO |
| `perturbation_response` | Figure 3, sensitivity per perturbation family |
| `alpha_response` | Figure 4, the same metrics against `alpha` at `k = 3` |
| `alpha_vs_k` | Figure 5, supplementary: the ordering is stable in `k` |

## Caveats these numbers carry

- **Table 2's model rows are not the published ones.** The FEM row reproduces
  exactly. The learned-operator rows come from the best identifiable legacy
  checkpoints, and the epoch used for the paper is not recoverable. Regenerate from
  a recorded training run before submission.
- **Table 6 is CPU only.** On CPU the FEM solve is about six times faster than U-NO
  inference. Re-run `cellreg runtime` on the GPU server before writing §3.4.
- **Table 5 uses the stored perturbed masks**, not regenerated ones. The generator
  parameters in the manuscript's Table 3 do not reproduce the T3/T4 masks that were
  actually used, and T3/T4 carry the robustness claim.

`docs/paper-todo-answers.md` has the detail on all three.
