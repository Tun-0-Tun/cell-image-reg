# cellreg

Contour-driven non-rigid registration of live-cell nuclei: a Navier–Cauchy
elasticity model solved by FEM, and Fourier / U-shaped neural operators trained as
surrogates of its solution operator.

Code for *Navier–Cauchy Elasticity and Neural Operators for Robust Contour-Driven
Registration of Live-Cell Nuclei* (MDPI *Mathematics*, in preparation). The
manuscript is in `../Math26_FNO_segm_stability`.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra nn --extra dev     # drop --extra nn for the FEM/figures side only
uv run cellreg info
```

Then import the raw data from the old project tree (masks, intensity frames,
landmark annotations, the perturbed masks and the trained checkpoints — about
260 MB):

```bash
uv run python scripts/import_legacy_data.py \
    --legacy ../cell_image_registration \
    --with-checkpoints --with-perturbed
```

`cellreg info` prints what is present and what is missing.

## The five-minute version

Everything the manuscript needs, from the imported data, on a laptop, no GPU:

```bash
# Table 2: registration error on the annotated landmarks       (~4 min)
uv run cellreg eval-landmarks --operators fem uno --name table2

# Table 4: paired significance tests                           (~5 s)
uv run cellreg stats --from-run table2 --reference uno --name stats

# Table 6: cost of one registration                            (~2 min)
uv run cellreg runtime --operators fem uno --name runtime-cpu

# Figures                                                      (~10 s)
uv run cellreg figures all --eval-run table2
```

The perturbation study is heavier (about 30 min on CPU for two operators):

```bash
uv run cellreg severity   --name severity
uv run cellreg robustness --operators fem uno --name robustness
uv run cellreg figures all --eval-run table2 --robustness-run robustness --severity-run severity
```

## Training

Training needs the supervised dataset: every within-sequence frame pair, solved by
FEM. The full build is 2752 pairs and about 2.7 GB.

```bash
uv run cellreg build-pairs --sequences all                  # ~25 min
uv run cellreg train --model uno --epochs 100 --name uno-v1
uv run cellreg eval-landmarks --operators fem uno@uno-v1 --name table2-v1
```

On a laptop, shrink both ends — the pipeline is identical, only smaller:

```bash
uv run cellreg build-pairs --stride 4                       # ~15 s, 174 pairs
uv run cellreg train --model uno --epochs 2 --batch-size 4 --device cpu
```

Leave-one-sequence-out, which the manuscript still needs:

```bash
for seq in Series015 Series020-021 Series036 Series060; do
  uv run cellreg train --model uno --split loso --held-out $seq --name loso-uno-$seq
done
```

## On a GPU server

The full experiment plan runs from one script, pinned to one GPU and one CPU
core so it cannot take over the machine:

```bash
# on the laptop: the repository carries no data, so send the 33 MB it needs
uv run python scripts/pack_data.py && scp cellreg-data.tar.gz server:~/cellreg/

# on the server
uv sync --extra nn
tar xzf cellreg-data.tar.gz && uv run cellreg check-data --verify-hashes
SMOKE=1 bash scripts/run_server.sh core          # ~10 min, checks the chain
GPU=0 bash scripts/run_server.sh                 # the real plan
```

It is resumable: each step is a named run and a finished one is skipped. At the
end it writes `cellreg-results-<host>-<date>.tar.gz`, which unpacks at the
repository root and lets every figure and table be rebuilt locally with no GPU.

`docs/server-run.md` has the stages, the timings, the knobs and what differs
from the published run.

## How results are stored

Every command that produces a number writes a run directory:

```
runs/<run_id>/
  config.yaml     the fully resolved configuration
  manifest.json   git commit, host, device, package versions, timing
  metrics.jsonl   one record per epoch or evaluated unit
  summary.json    the headline numbers
  checkpoints/    best.pth, last.pth
  artifacts/      the tables and arrays this run produced
```

and appends to `runs/index.csv`. Figures are built from those artifacts and never
recompute anything, so a figure cannot disagree with the table it came from.

```bash
uv run cellreg runs                 # what has been run
uv run cellreg runs --show table2   # one run's config and summary
```

This is deliberate: in the previous version of this project the published table
could not be traced back to the checkpoint that produced it, and it still cannot
be. See `docs/legacy-map.md`.

## Commands

| Command | What it does |
|---|---|
| `info` | paths, data status, environment |
| `check-data` | verify the raw inputs are complete and intact |
| `build-pairs` | solve the FEM problem for every training pair |
| `train` | train one operator (`--split random \| frame_disjoint \| loso`) |
| `eval-landmarks` | registration error on the I/B/L landmarks → Table 2 |
| `stats` | paired Wilcoxon + bootstrap CI, Holm-corrected → Table 4 |
| `severity` | `c`, `c'` and `alpha(k)` for each perturbation family |
| `robustness` | operator response to mask perturbations → Table 5 |
| `runtime` | cost of one registration → Table 6 |
| `figures` | rebuild the manuscript figures |
| `runs` | list or inspect runs |
| `depth-profile` | how far into the nucleus a contour perturbation propagates |
| `identify` | infer which architecture a checkpoint belongs to |

`cellreg <command> --help` for options.

## Reading order

- `docs/paper-todo-answers.ru.md` — every `\TD` in the manuscript that the code
  can answer, and the places where the paper and the implementation disagree, in
  Russian and in detail. **Read this before editing the `.tex`.**
  `docs/paper-todo-answers.md` is the shorter English version.
- `docs/legacy-map.md` — where each old file went, which checkpoint is which, and
  the bugs found while porting.
- `docs/server-run.md` — running the plan on a GPU server and bringing the
  results back.
- `CLAUDE.md` — the conventions that are easy to get wrong.

## Tests

```bash
uv run pytest            # ~30 s, no GPU, no data needed for most of it
```

The FEM tests check the discretisation against properties of the equation it
solves — rigid motions carry no energy, the solution interpolates its own boundary
data, the operator is linear — rather than against stored numbers.
