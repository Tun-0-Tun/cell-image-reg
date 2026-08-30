# Running the experiment on the server

One GPU, one CPU core, resumable, and it packages its own results.

## Once, on the server

```bash
git clone <repo> cellreg && cd cellreg
uv sync --extra nn
```

The repository carries no data. Copy the raw inputs across (about 260 MB: four
mask stacks, four intensity stacks, twelve landmark files, thirteen perturbed
mask stacks per sequence):

```bash
# from the laptop
rsync -av data/raw/ server:~/cellreg/data/raw/
```

Then check that it sees everything:

```bash
uv run cellreg info
```

Every sequence should print `built=no` and no `MISSING`. The checkpoints listed
are the old ones; the plan does not use them, it retrains from scratch.

## Run it

```bash
GPU=0 bash scripts/run_server.sh
```

That pins the job to GPU 0 and one CPU thread (`OMP_NUM_THREADS`, `MKL`,
`OPENBLAS`, `NUMEXPR`, `VECLIB`, plus `torch.set_num_threads`). Nothing else on
the machine is touched.

Look at the plan before committing to it:

```bash
DRY=1 bash scripts/run_server.sh
```

Run one stage at a time if you prefer:

```bash
bash scripts/run_server.sh data       # the supervised dataset, CPU only
bash scripts/run_server.sh train      # the six models, seed 0
bash scripts/run_server.sh seeds      # two more seeds for U-NO and FNO+intensity
bash scripts/run_server.sh eval       # every table and every metric
bash scripts/run_server.sh loso       # leave-one-sequence-out, stage E1.4
bash scripts/run_server.sh modes      # the spectral-mode sweep
```

`core` is `data + train + seeds + eval`. With no argument it runs everything.

**It is resumable.** Each step is a named run; a step whose run is already
marked `done` is skipped. Interrupt it, restart it, add a stage later — nothing
is redone. A failed step is logged and the rest continues; the failures are
listed at the end.

Long job, so run it under `tmux` or `nohup`:

```bash
tmux new -s cellreg
GPU=0 bash scripts/run_server.sh 2>&1 | tee runs/driver.log
```

Per-step logs land in `runs/logs/<step>.log`.

## What it runs, and roughly how long

Times assume one modern GPU and one CPU core. Training dominates; the CPU
steps are the FEM solves.

| Stage | Steps | Where | Rough time |
|---|---|---|---|
| `data` | rebuild all 2752 pairs with FEM | CPU | ~20 min |
| `train` | 6 models × 100 epochs (early stop 15) | GPU | 5–8 h |
| `seeds` | 4 more runs (U-NO, FNO+int × seeds 1, 2) | GPU | 3–5 h |
| `eval` | Table 2, Table 4, severity, robustness ×2, depth profile, runtime | mixed | ~2 h |
| `loso` | 4 held-out folds + frame-disjoint split | GPU | 4–6 h |
| `modes` | 6 mode variants + their evaluation | GPU | 5–7 h |

Everything: roughly a day. `core` alone: 10–15 hours.

Knobs, if that is too much:

```bash
EPOCHS=50 PATIENCE=10 bash scripts/run_server.sh core
BATCH=8 bash scripts/run_server.sh core      # if the GPU is small
```

## What is different from the published run

The plan is not a re-run of the old code; four defects are corrected, and one is
kept deliberately.

**Corrected.**

- *Boundary rasterisation.* The original bounds check had the two frame
  dimensions swapped and dropped 25 of 100 Dirichlet samples on B1 and 3–8 on B3
  — a third of the perturbation energy on B1 — while FEM, which solves from the
  point list, was unaffected. Training now uses `--raster-bounds fixed`.
  `legacy` still exists, and is what the old checkpoints need.
- *Incomplete dataset.* The old training set had 213 of B4's 595 pairs.
  Rebuilding from scratch fixes it: 2752 pairs, not 2370.
- *Batch construction.* The old collate function grouped a batch by sequence and
  then returned only the first group, so part of every mixed batch produced no
  gradient. Batches now come from a single sequence and nothing is dropped.
- *Provenance.* Every number is written by a named run that records its config,
  the git commit, the host, the device and the package versions. The old tree
  could not link a published number to the checkpoint behind it.

**Kept.** The FEM discretisation itself: P1 triangles, ν = 0.4, the same
contour sampling and the same mesh. The only change is the linear solver —
Dirichlet rows are eliminated and the SPD system is factorised, instead of a
dense least-squares solve of the saddle-point system. The two agree to 1e-4 px
and the new one is about seven times faster. `--fem-solver dense_saddle`
restores the original if you want to check.

## What comes back

At the end the driver writes an archive:

```
cellreg-results-<host>-<date>.tar.gz
```

It holds, per run: `config.yaml`, `manifest.json`, `summary.json`,
`metrics.jsonl`, `split.json` and everything in `artifacts/` — the tables, the
per-frame error curves, the severity and robustness numbers, the depth profiles
and the timings. Plus `runs/index.csv`, the step logs and a `collection.json`
listing what finished. Model weights are **not** included; add
`--with-checkpoints` to `scripts/collect_results.py` if you want them (~1 GB).

Typically 5–20 MB. Download and unpack it next to the repository on the laptop:

```bash
scp server:~/cellreg/cellreg-results-*.tar.gz .
tar xzf cellreg-results-*.tar.gz          # restores runs/ and results/
uv run cellreg runs                       # the registry, as it was on the server
uv run cellreg figures all --eval-run table2 \
    --robustness-run robustness-intersection --severity-run severity
```

Every figure and table is rebuilt from those artifacts alone, with no GPU and no
recomputation.

## If something goes wrong

| Symptom | Cause |
|---|---|
| `no built pairs for <seq>` | run the `data` stage first |
| `run '<name>' already exists` | shouldn't happen — the driver passes `--overwrite`; check the run is not half-written |
| CUDA out of memory | `BATCH=8` or `BATCH=4`; B2 is 512×512 and is the heaviest |
| the job takes every core | `OMP_NUM_THREADS` was overridden; the driver sets it to 1 unless you set it yourself |
| `import neuralop` fails | `uv sync --extra nn`; neuraloperator 0.2.0 has undeclared imports, which the extra supplies |
| a step failed, the rest ran | intended; read `runs/logs/<step>.log`, fix, re-run the same command — finished steps are skipped |
