#!/usr/bin/env bash
#
# Run the experiment plan on a server, pinned to one GPU and one CPU core.
#
#   bash scripts/run_server.sh              # everything, in order
#   bash scripts/run_server.sh core         # dataset + main models + evaluation
#   bash scripts/run_server.sh loso modes   # only these stages
#   GPU=2 bash scripts/run_server.sh        # pick a GPU
#   DRY=1 bash scripts/run_server.sh        # print the plan, run nothing
#
# Every step is a named `cellreg` run.  A step whose run is already marked done
# is skipped, so the script can be interrupted and restarted, and a stage can be
# added later without redoing the rest.
#
# Nothing here writes outside $CELLREG_DATA and $CELLREG_RUNS.

set -uo pipefail

# --------------------------------------------------------------------------
# one core, one GPU
# --------------------------------------------------------------------------
# These must be set before numpy/torch are imported, hence here and not in
# Python.  Without them BLAS alone will take every core on the machine.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS
export VECLIB_MAXIMUM_THREADS=$OMP_NUM_THREADS
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export TOKENIZERS_PARALLELISM=false
# U-NO upsamples, and the backward of the anti-aliased bicubic kernel is not
# implemented on Apple MPS.  Harmless on CUDA; lets the smoke run work on a Mac.
export PYTORCH_ENABLE_MPS_FALLBACK=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export CELLREG_DATA=${CELLREG_DATA:-$ROOT/data}
export CELLREG_RUNS=${CELLREG_RUNS:-$ROOT/runs}

EPOCHS=${EPOCHS:-100}
PATIENCE=${PATIENCE:-15}
BATCH=${BATCH:-16}
DRY=${DRY:-0}
SMOKE=${SMOKE:-0}

# SMOKE runs the whole chain in a few minutes on a strided dataset, into its own
# data and runs directories so it cannot touch a real result.  Use it to check
# the environment on the server before committing a day of GPU to the real plan.
STRIDE_ARGS=()
SMOKE_TRAIN=()
PERTURBATIONS=(linear_diff_2 linear_diff_-2 trig_1 trig3 nonlinear1)
if [[ "$SMOKE" == "1" ]]; then
    export CELLREG_DATA="$ROOT/data-smoke"
    export CELLREG_RUNS="$ROOT/runs-smoke"
    mkdir -p "$CELLREG_DATA"
    [[ -e "$CELLREG_DATA/raw" ]] || ln -s "$ROOT/data/raw" "$CELLREG_DATA/raw"
    STRIDE_ARGS=(--stride 8)
    SMOKE_TRAIN=(--max-batches-per-epoch 2)
    EPOCHS=2
    PATIENCE=0
    BATCH=4
    PERTURBATIONS=(linear_diff_2 trig3)
fi

# Robustness uses every family in the real plan and a reduced set in the smoke.
ROBUST_ARGS=()
[[ "$SMOKE" == "1" ]] && ROBUST_ARGS=(--perturbations "${PERTURBATIONS[@]}")

LOGS="$CELLREG_RUNS/logs"
mkdir -p "$LOGS"

# One driver at a time per runs directory.  Two concurrent drivers interleave:
# the second skips steps the first has not finished writing, and both append to
# the same registry.
LOCK="$CELLREG_RUNS/.driver.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
    echo "another driver is running (lock: $LOCK)"
    echo "if that is stale, remove it: rmdir '$LOCK'"
    exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT INT TERM

CELLREG=(uv run --no-sync cellreg)

# --------------------------------------------------------------------------
# step runner: skip if already done, log to its own file, keep going on failure
# --------------------------------------------------------------------------
FAILED=()

step() {
    local name="$1"; shift
    local manifest="$CELLREG_RUNS/$name/manifest.json"

    if [[ -f "$manifest" ]] && grep -q '"status": "done"' "$manifest"; then
        printf '  [skip] %s\n' "$name"
        return 0
    fi

    if [[ "$DRY" == "1" ]]; then
        printf '  [plan] %s :: %s\n' "$name" "$*"
        return 0
    fi

    printf '  [run ] %s ... ' "$name"
    local started=$SECONDS
    if "${CELLREG[@]}" --quiet "$@" --name "$name" --overwrite \
            > "$LOGS/$name.log" 2>&1; then
        printf 'ok (%ds)\n' "$((SECONDS - started))"
    else
        printf 'FAILED (%ds) -- see %s\n' "$((SECONDS - started))" "$LOGS/$name.log"
        FAILED+=("$name")
    fi
}

want() {  # is this stage requested?
    [[ ${#STAGES[@]} -eq 0 ]] && return 0
    local s
    for s in "${STAGES[@]}"; do [[ "$s" == "$1" ]] && return 0; done
    return 1
}

STAGES=("$@")
SEQS=(Series015 Series020-021 Series036 Series060)

# The five variants of the paper, plus the undocumented intensity-channel one.
MAIN_MODELS=(fno_small fno_large fno_intensity_small fno_intensity_large fno_intensity_channel uno)

train_args=(--epochs "$EPOCHS" --patience "$PATIENCE" --batch-size "$BATCH"
            --device auto --num-workers 0 --raster-bounds fixed "${SMOKE_TRAIN[@]+"${SMOKE_TRAIN[@]}"}")

echo "cellreg experiment plan"
echo "  root     $ROOT"
echo "  data     $CELLREG_DATA"
echo "  runs     $CELLREG_RUNS"
echo "  GPU      $CUDA_VISIBLE_DEVICES,  CPU threads $OMP_NUM_THREADS"
echo "  epochs   $EPOCHS (patience $PATIENCE), batch $BATCH"
[[ "$SMOKE" == "1" ]] && echo "  SMOKE    strided dataset, 2 short epochs, separate data-smoke/ and runs-smoke/"
echo "  stages   ${STAGES[*]:-all}"
echo

# --------------------------------------------------------------------------
# Preflight: is the raw data actually here?
# --------------------------------------------------------------------------
if [[ "$DRY" != "1" ]]; then
    if ! "${CELLREG[@]}" check-data; then
        echo
        echo "raw data is incomplete -- see docs/server-run.md for how to get it here"
        exit 1
    fi
    echo
fi

# --------------------------------------------------------------------------
# Stage: dataset
# --------------------------------------------------------------------------
# Rebuilt from scratch, which also fixes the incomplete B4 in the old dataset
# (213 of its 595 pairs).  CPU only, roughly 15 minutes on one core.
if want core || want data; then
    echo "== dataset =="
    step build-full build-pairs --sequences all "${STRIDE_ARGS[@]+"${STRIDE_ARGS[@]}"}"
    echo
fi

# --------------------------------------------------------------------------
# Stage: the models of the paper, corrected rasterisation, seed 0
# --------------------------------------------------------------------------
if want core || want train; then
    echo "== training, random split, seed 0 =="
    for m in "${MAIN_MODELS[@]}"; do
        step "train-$m-s0" train --model "$m" --seed 0 --split random "${train_args[@]}"
    done
    echo
fi

# --------------------------------------------------------------------------
# Stage: repeated seeds
# --------------------------------------------------------------------------
# Needed before any statement about differences of a few hundredths of a pixel:
# without repeats there is nothing to compare the between-method gap against.
if want core || want seeds; then
    echo "== repeated seeds for the two headline models =="
    for m in uno fno_intensity_large; do
        for s in 1 2; do
            step "train-$m-s$s" train --model "$m" --seed "$s" --split random "${train_args[@]}"
        done
    done
    echo
fi

# --------------------------------------------------------------------------
# Stage: splits that do not leak
# --------------------------------------------------------------------------
if want loso; then
    echo "== leave-one-sequence-out, U-NO (stage E1.4) =="
    for seq in "${SEQS[@]}"; do
        step "loso-uno-$seq" train --model uno --split loso --held-out "$seq" "${train_args[@]}"
    done
    echo "== frame-disjoint split, U-NO =="
    step train-uno-framedisjoint train --model uno --split frame_disjoint "${train_args[@]}"
    echo
fi

# --------------------------------------------------------------------------
# Stage: spectral-mode sweep
# --------------------------------------------------------------------------
# The manuscript's own proposed test of its mechanism.  The plain sweep varies
# parameters along with the modes; the two _matched variants hold parameters at
# the baseline's 14.4M so the two explanations can be told apart.
if want modes; then
    echo "== spectral-mode sweep =="
    for m in uno_modes4 uno_modes8 uno_modes16 uno_modes32 \
             uno_modes8_matched uno_modes32_matched; do
        step "train-$m-s0" train --model "$m" --seed 0 --split random "${train_args[@]}"
    done
    echo
fi

# --------------------------------------------------------------------------
# Evaluation.  Everything below reads checkpoints and writes tables.
# --------------------------------------------------------------------------
done_run() {  # has this run finished?
    local manifest="$CELLREG_RUNS/$1/manifest.json"
    [[ -f "$manifest" ]] && grep -q '"status": "done"' "$manifest"
}

# `mapfile` is bash 4; this stays portable to the bash 3.2 on macOS.
read_lines_into() {  # read_lines_into VAR < <(producer)
    local __name="$1" __line
    eval "$__name=()"
    while IFS= read -r __line; do
        [[ -n "$__line" ]] && eval "$__name+=(\"\$__line\")"
    done
}

operators_from() {  # "fem" plus every finished run named train-<model>-<suffix>
    local suffix="$1"; shift
    local ops=(fem) m n
    for m in "$@"; do
        n="train-$m-$suffix"
        done_run "$n" && ops+=("$m@$n")
    done
    printf '%s\n' "${ops[@]}"
}

if want core || want eval; then
    echo "== evaluation =="

    read_lines_into OPS < <(operators_from s0 "${MAIN_MODELS[@]}")

    UNO_OP=""
    done_run train-uno-s0 && UNO_OP="uno@train-uno-s0"
    COMPARE=()
    [[ -n "$UNO_OP" ]] && COMPARE=(--compare "$UNO_OP")

    if [[ ${#OPS[@]} -le 1 ]]; then
        echo "  no finished training runs; run the train stage first"
    else
        echo "  operators: ${OPS[*]}"

        # Table 2 and the per-frame curves everything else reads.
        step table2 eval-landmarks --operators "${OPS[@]}" --sequences all --device auto

        # Table 4.  Clustered by sequence: frames within a sequence are one
        # autocorrelated trajectory, not independent samples.
        # Operators are named model@run, so the reference is too.
        if [[ -n "$UNO_OP" ]]; then
            step stats-uno stats --from-run table2 --reference "$UNO_OP" --cluster sid
            step stats-uno-perframe stats --from-run table2 --reference "$UNO_OP" --cluster none
            for k in I B L; do
                step "stats-uno-$k" stats --from-run table2 --reference "$UNO_OP" \
                    --cluster sid --kinds "$k"
            done
        else
            echo "  no finished U-NO run; skipping the paired tests"
        fi

        # Perturbation severity, including the change of the Dirichlet datum.
        step severity severity --sequences all --masks stored_only --matching index

        # Table 5, both regions.  `frame` reproduces the published metric,
        # `intersection` is the well-posed comparison.
        step robustness-frame robustness --operators "${OPS[@]}" --sequences all \
            --masks stored_only --region frame --reference fem "${COMPARE[@]+"${COMPARE[@]}"}" \
            "${ROBUST_ARGS[@]+"${ROBUST_ARGS[@]}"}" --device auto
        step robustness-intersection robustness --operators "${OPS[@]}" --sequences all \
            --masks stored_only --region intersection --reference fem "${COMPARE[@]+"${COMPARE[@]}"}" \
            "${ROBUST_ARGS[@]+"${ROBUST_ARGS[@]}"}" --device auto

        # Where in the nucleus a contour perturbation lands.
        step depth-profile depth-profile --operators "${OPS[@]}" --sequences all \
            --perturbations "${PERTURBATIONS[@]}" \
            --masks stored_only --device auto

        # Table 6, on the GPU this time.
        step runtime-gpu runtime --operators "${OPS[@]}" --source Series015 \
            --n-pairs 20 --repeats 5 --batch-size 8 --device auto
    fi
    echo
fi

if want modes; then
    echo "== evaluation of the mode sweep =="
    read_lines_into MODE_OPS < <(operators_from s0 \
        uno_modes4 uno_modes8 uno_modes16 uno uno_modes32 \
        uno_modes8_matched uno_modes32_matched)
    if [[ ${#MODE_OPS[@]} -gt 1 ]]; then
        step modes-table2 eval-landmarks --operators "${MODE_OPS[@]}" --sequences all --device auto
        step modes-depth depth-profile --operators "${MODE_OPS[@]}" --sequences all \
            --perturbations "${PERTURBATIONS[@]}" --masks stored_only --device auto
        MODE_COMPARE=()
        done_run train-uno-s0 && MODE_COMPARE=(--compare "uno@train-uno-s0")
        step modes-robustness robustness --operators "${MODE_OPS[@]}" --sequences all \
            --masks stored_only --region intersection --reference fem \
            "${MODE_COMPARE[@]+"${MODE_COMPARE[@]}"}" \
            "${ROBUST_ARGS[@]+"${ROBUST_ARGS[@]}"}" --device auto
    fi
    echo
fi

if want loso; then
    echo "== evaluation of the held-out folds =="
    for seq in "${SEQS[@]}"; do
        n="loso-uno-$seq"
        # Each fold is scored only on the sequence it never saw.
        done_run "$n" && step "eval-$n" eval-landmarks \
            --operators fem "uno@$n" --sequences "$seq" --device auto
    done
    echo
fi

# --------------------------------------------------------------------------
# Stage: FEM with a low-pass filter as a baseline (no training)
# --------------------------------------------------------------------------
# Does truncating the FEM field to K modes (FEM-T) or low-passing the Dirichlet
# datum to M harmonics (FEM-S) give what U-NO gives?  The whole curve, not one
# value: picking K or M by landmark error would be fitting to the test.  The
# `inf` points must reproduce plain FEM exactly.  `bash scripts/run_server.sh
# filtered`, then `uv run python scripts/filtered_fem_report.py`.
if want filtered; then
    echo "== filtered FEM baselines =="
    # The three-seed U-NO mean needs seeds 1 and 2 on the landmarks (GPU).
    step seeds-table2 eval-landmarks --operators fem uno@train-uno-s1 uno@train-uno-s2 \
        --sequences all --device auto
    # plain FEM, then each `inf` point while its cache entry is still hot
    FFEM=(fem fem_trunc:inf fem_smooth:inf fem_trunc:8 fem_trunc:12 fem_trunc:16
          fem_trunc:24 fem_trunc:32 fem_smooth:2 fem_smooth:4 fem_smooth:8 fem_smooth:16)
    step ffem-accuracy eval-landmarks --operators "${FFEM[@]}" --sequences all --device cpu
    step ffem-robustness robustness --operators "${FFEM[@]}" --sequences all \
        --masks stored_only --region intersection --reference fem --device cpu
    step ffem-depth depth-profile --operators "${FFEM[@]}" --sequences all \
        --masks stored_only --device cpu
    # U-NO's depth response on T3 is the one place filtering does not reproduce
    # it; seed 0 alone cannot carry that, so seeds 1 and 2 as well (GPU).
    step ffem-depth-seeds depth-profile --operators uno@train-uno-s1 uno@train-uno-s2 \
        --sequences all --masks stored_only --device auto
    step ffem-runtime-cpu runtime --operators fem fem_trunc:24 fem_smooth:8 fem_trunc:16 fem_smooth:4 \
        --source Series015 --n-pairs 20 --repeats 5 --device cpu
    echo
fi

# --------------------------------------------------------------------------
# Stage: mechanism -- what U-NO learns, epoch by epoch (plan, block 1)
# --------------------------------------------------------------------------
# Table 2's U-NO again, with the weights kept along the way and no early stop
# (train-uno-s0 ran all 100 epochs anyway).  Each kept checkpoint is scored on
# the landmarks and on how it treats the field's harmonics along the contour;
# the epoch is never chosen by landmark error.  Then the mode sweep's
# sensitivity on the corrected masks: modes-robustness predates cd1c88b.
# `uv run python scripts/mechanism_report.py` builds the tables and figures.
if want mechanism; then
    echo "== mechanism: U-NO epoch by epoch, mode sweep on corrected masks =="
    SAVED=(1 2 5 10 20 30 40 50 60 70 80 90 100)
    step train-uno-epochs train --model uno --seed 0 --split random "${train_args[@]}" \
        --patience 0 --save-epochs "${SAVED[@]}"
    EPOCH_OPS=()
    for e in "${SAVED[@]}"; do
        [[ -f "$CELLREG_RUNS/train-uno-epochs/checkpoints/epoch_$(printf %03d "$e").pth" ]] \
            && EPOCH_OPS+=("uno@train-uno-epochs:$e")
    done
    if [[ ${#EPOCH_OPS[@]} -gt 0 ]]; then
        step epochs-landmarks eval-landmarks --operators "${EPOCH_OPS[@]}" --sequences all --device auto
        read_lines_into SEED_OPS < <(operators_from s0 uno; operators_from s1 uno; operators_from s2 uno)
        SEED_OPS=($(printf '%s\n' "${SEED_OPS[@]}" | grep -v '^fem$'))
        # test pairs of the random split, the same for every seed
        step epochs-spectrum boundary-spectrum --operators fem fem_smooth:8 fem_trunc:16 \
            "${EPOCH_OPS[@]}" "${SEED_OPS[@]}" --split-run train-uno-epochs --device auto
    fi
    read_lines_into MODE_OPS < <(operators_from s0 \
        uno_modes4 uno_modes8 uno_modes16 uno uno_modes32 \
        uno_modes8_matched uno_modes32_matched)
    if [[ ${#MODE_OPS[@]} -gt 1 ]]; then
        step modes-robustness-v2 robustness --operators "${MODE_OPS[@]}" --sequences all \
            --masks stored_only --region intersection --reference fem --device auto
        step modes-depth-v2 depth-profile --operators "${MODE_OPS[@]}" --sequences all \
            --masks stored_only --device auto
    fi
    echo
fi

# --------------------------------------------------------------------------
# Stage: an operator trained on synthetic nuclei only (plan, block 2)
# --------------------------------------------------------------------------
# Generator calibrated to the datum spectrum of neighbouring real frames (masks
# only), 25k pairs through the real FEM pipeline (one core, ~1.5-2 h, ~14 GB in
# float16), then U-NO with a signed-distance channel twice: on the frame, and
# on a 128x128 canonical grid.  Ten epochs of 20k pairs is about the number of
# samples Table 2's U-NO saw.  No real cell is used in training, so every
# sequence is a held-out one.  `uv run python scripts/synthetic_report.py`.
if want synthetic; then
    echo "== synthetic training =="
    SYN="$CELLREG_DATA/derived/synthetic"
    step synth-calibration calibrate-synthetic --n-pairs 400 --iterations 8
    step synth-build build-synthetic --calibration synth-calibration \
        --n-pairs "${SYN_PAIRS:-25000}" --pairs-root "$SYN" --dtype float16
    SYN_TRAIN=(--seed 0 --split random --epochs "${SYN_EPOCHS:-10}" --patience 0
               --batch-size "$BATCH" --device auto --num-workers 0 --raster-bounds fixed
               --pairs-root "$SYN" --sequences all)
    step train-uno-synth train --model uno_sdf "${SYN_TRAIN[@]}"
    step train-uno-synth-c128 train --model uno_sdf "${SYN_TRAIN[@]}" --canonical-grid 128
    SYN_OPS=()
    for n in train-uno-synth train-uno-synth-c128; do done_run "$n" && SYN_OPS+=("uno_sdf@$n"); done
    if [[ ${#SYN_OPS[@]} -gt 0 ]]; then
        step synth-landmarks eval-landmarks --operators fem fem_smooth:8 "${SYN_OPS[@]}" \
            --sequences all --device auto
        step synth-robustness robustness --operators fem "${SYN_OPS[@]}" --sequences all \
            --masks stored_only --region intersection --reference fem --device auto
        step synth-depth depth-profile --operators fem "${SYN_OPS[@]}" --sequences all \
            --masks stored_only --device auto
    fi
    echo
fi

# --------------------------------------------------------------------------
# package
# --------------------------------------------------------------------------
if [[ "$DRY" != "1" ]]; then
    echo "== packaging =="
    uv run --no-sync python scripts/collect_results.py || true
fi

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "FAILED steps: ${FAILED[*]}"
    echo "logs in $LOGS"
    exit 1
fi
echo "all steps finished"
"${CELLREG[@]}" runs
