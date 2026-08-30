# CLAUDE.md — cellreg

Code for the manuscript *Navier–Cauchy Elasticity and Neural Operators for Robust
Contour-Driven Registration of Live-Cell Nuclei* (MDPI *Mathematics*).
The LaTeX sources live in the sibling directory `../Math26_FNO_segm_stability`.

## What the project is about

Nuclei in time-lapse microscopy move and deform. The deformation is modelled as a
Navier–Cauchy (linear elasticity) Dirichlet problem posed on the nucleus interior,
whose boundary datum comes from matched contour points — **not** from image
intensity, because the interior structures have their own motion and that motion is
what the downstream biology measures.

FEM solves that problem (`G_h`). The paper asks whether a neural operator (`G_θ`,
FNO or U-NO) trained on FEM solutions is (a) as accurate and (b) less sensitive to
segmentation errors in the contour.

Two claims carry the paper:

1. **Accuracy.** U-NO matches FEM on landmark error; plain FNO does not.
2. **Robustness.** Under perturbations of the mask, U-NO's field changes less than
   FEM's — most clearly for high-amplitude trigonometric warps.

Accuracy is measured against laser-etched grid landmarks (I/B/L points), which are
independent of both operators. FEM is the *supervision signal*, not ground truth —
that is why a surrogate can match the solver it imitates.

## Conventions that are easy to get wrong

- **Fields are backward.** `fields[t]` is defined on the nucleus of frame `t+1` and
  maps it onto frame `t`. `solve_pair(mask_domain, mask_target)` follows the same
  order: the mesh is built on `mask_domain`.
- **Points are `(x, y)` = `(column, row)`** everywhere in the contour and landmark
  code, while images are `(row, column)`.
- **Sequence names.** The paper calls them B1–B4; the files are Series015,
  Series020-021, Series036, Series060, in that order. `cellreg.sequences` owns the
  mapping — do not repeat it anywhere else.
- **Only the Poisson ratio matters.** `E` cancels from the Dirichlet problem;
  `ν = 0.4` is the value behind every published number.
- **The final "mean" column of Table 2 is unweighted** across I/B/L, though the
  categories differ in size by two orders of magnitude (4 inner vs 864 line points
  in B1). Changing that changes the ranking of the methods. It is also the residue
  of two opposite effects that nearly cancel, so it measures very little.
- **The independent unit is the sequence, and there are four.** Frames within a
  sequence are one autocorrelated trajectory, because the fields are composed
  along it. `cellreg stats` clusters by sequence by default; anything that pairs
  over frames reports p-values two orders of magnitude too small.

## Layout

```
src/cellreg/
  sequences.py     the four sequences; loading masks, images, landmarks
  contours/        chain-code tracing -> ordered contour -> Dirichlet datum
  fem/             mesh, P1 assembly, Dirichlet solve, rasterisation  (= G_h)
  perturb.py       the three perturbation families; severity c, c', alpha
  data/            pair enumeration, dataset build, splits, torch dataset
  models.py        the five model variants; checkpoint identification
  training.py      one training loop for all variants (gamma = intensity term)
  inference.py     sequence fields from either operator
  metrics/         landmark error, field metrics (MSE/EPE/JDE), paired stats
  eval_*.py        accuracy, robustness, runtime experiments
  figures/         manuscript figures, rebuilt from stored tables
  runs.py          run directories and the run registry
  cli.py           the `cellreg` command
```

Data and outputs are addressed only through `cellreg.paths`, driven by
`CELLREG_DATA` and `CELLREG_RUNS`. Nothing writes outside `data/derived`, `runs/`
and `results/`.

## Working rules

- **Every number goes through a run.** Commands write `runs/<id>/` with a resolved
  config, a manifest (git commit, host, device, versions) and the tables. Figures
  read those tables and never recompute. This exists because the original project
  could not link a published number back to the checkpoint that produced it — do
  not add a code path that bypasses it.
- **Keep the FEM path exact.** `fem/` reproduces the original pipeline to ~1e-4 px
  and the landmark errors bit-for-bit. Before changing anything there, run
  `tests/test_fem.py` and re-run `cellreg eval-landmarks --operators fem`; the FEM
  row of Table 2 must stay `I=5.77 B=4.61 L=4.28`, mean `4.89`.
- **`neuraloperator` is pinned to 0.2.0** because the released checkpoints use its
  state-dict layout. It has undeclared imports (torchvision, wandb, zarr, h5py);
  they are in the `nn` extra on purpose. Do not "upgrade to tidy this up" without
  retraining everything.
- **Perturbed masks: prefer the stored ones.** The original generator seeds were
  not recorded, so regenerating T3/T4 gives a much milder perturbation than the
  masks actually used (MSE response 0.08 vs 0.64). `--masks stored` is the default
  for good reason; `--masks generated` answers a different question.
- Docstrings say *why*, not *what*. Where the code disagrees with the manuscript,
  the docstring says so and points at `docs/paper-todo-answers.md`.

## State of the manuscript

`../Math26_FNO_segm_stability/revision-plan.md` tracks the revision. Text stages
T1–T7 are done; T8 (final polish) is open. The `\TD{...}` markers in the `.tex`
are the open items, split into figure work (track F) and computation (track E).

`docs/paper-todo-answers.ru.md` (Russian, detailed) and
`docs/paper-todo-answers.md` (English, shorter) answer every `\TD` that the code
can answer, and list the places where the manuscript and the implementation
disagree. Read one of them before editing the `.tex`.

Open computational items and the command that closes each:

| Stage | What | Command |
|---|---|---|
| E1.1 | paired significance tests | `cellreg stats` — **done**, see `runs/stats-uno`; nothing is significant at n = 4 sequences |
| E1.2 | robustness table | `cellreg robustness` — **done**, see `runs/robustness-stored` |
| E1.3 | runtime | `cellreg runtime` — done on CPU, **needs a GPU run** |
| E1.4 | leave-one-sequence-out | `cellreg train --split loso --held-out ...` ×4, **needs GPU** |
| E1.6 | missing facts | answered in `docs/paper-todo-answers.md` |

## Reproducing on a GPU server

`scripts/run_server.sh` is the whole plan: dataset, six models, repeated seeds,
LOSO, the spectral-mode sweep, and every table. One GPU, one CPU core,
resumable, and it packages its own results. See `docs/server-run.md`.

```bash
uv run python scripts/pack_data.py          # 33 MB of raw inputs -> one archive
SMOKE=1 bash scripts/run_server.sh core     # ~10 min, own data-smoke/ runs-smoke/
GPU=0 bash scripts/run_server.sh            # the real plan, ~1 day
```

Data never goes through git. `scripts/pack_data.py` packs it with a sha256
manifest, `cellreg check-data --verify-hashes` verifies it, and the driver runs
that check before anything else. The perturbation steps use `--masks
stored_only` so a missing stack fails loudly instead of silently regenerating a
much milder T3.

Add a stage by adding a `step` line; a finished step is skipped on the next run,
so nothing is recomputed. Do not add a code path that writes results outside a
named run.

## Defects corrected for the clean re-run

These were in the original code and are fixed here. Two are switchable because
the released checkpoints depend on the old behaviour.

- **Rasterisation bounds** (`--raster-bounds`, default `fixed`). The original
  check had H and W swapped and dropped 25 of 100 Dirichlet samples on B1, 3-8
  on B3 - a third of the perturbation energy on B1 - while leaving FEM
  untouched. `legacy` reproduces it and is what the imported checkpoints need.
- **Incomplete dataset.** The old training set held 213 of B4's 595 pairs.
  Rebuilding gives 2752.
- **Batch construction.** The old collate returned only the first sequence group
  of each batch.
- **Pseudo-replication in the statistics** (`stats --cluster`, default `sid`).
- **Comparison region for robustness** (`robustness --region`, default `frame`
  to reproduce the published metric; use `intersection` for the well-posed one).
- **FEM solver** (`--fem-solver`, default `sparse_direct`). `dense_saddle`
  restores the original dense least-squares solve; they agree to 1e-4 px.
