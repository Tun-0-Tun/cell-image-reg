#!/usr/bin/env bash
# Rebuild every table and figure in the manuscript.
#
#   bash scripts/reproduce.sh cpu     evaluation and figures only, no training
#   bash scripts/reproduce.sh gpu     the above, plus the dataset and LOSO training
#
# Runs are named, so re-running overwrites in place instead of accumulating.
set -euo pipefail

MODE="${1:-cpu}"
RUN="uv run cellreg"
SEQS=(Series015 Series020-021 Series036 Series060)

echo "== environment =="
$RUN info

if [[ "$MODE" == "gpu" ]]; then
    echo "== supervised dataset (FEM reference fields) =="
    $RUN build-pairs --sequences all --name build-full --overwrite

    echo "== training =="
    for model in fno_small fno_large fno_intensity_small fno_intensity_large uno; do
        $RUN train --model "$model" --epochs 100 --patience 15 \
            --name "train-$model" --overwrite
    done

    echo "== leave-one-sequence-out (stage E1.4) =="
    for seq in "${SEQS[@]}"; do
        $RUN train --model uno --split loso --held-out "$seq" --epochs 100 \
            --patience 15 --name "loso-uno-$seq" --overwrite
    done

    OPERATORS=(fem fno_small@train-fno_small fno_large@train-fno_large \
               fno_intensity_small@train-fno_intensity_small \
               fno_intensity_large@train-fno_intensity_large uno@train-uno)
else
    # Fall back to the imported legacy checkpoints.
    OPERATORS=(fem fno_small fno_large fno_intensity_small fno_intensity_large uno)
fi

echo "== Table 2: registration accuracy =="
$RUN eval-landmarks --operators "${OPERATORS[@]}" --name table2 --overwrite

echo "== Table 4: paired significance (stage E1.1) =="
$RUN stats --from-run table2 --reference uno --name stats-uno --overwrite

echo "== perturbation severity =="
$RUN severity --name severity --overwrite

echo "== Table 5: robustness (stage E1.2) =="
$RUN robustness --operators fem uno --masks stored --reference fem --compare uno \
    --name robustness --overwrite

echo "== Table 6: runtime (stage E1.3) =="
$RUN runtime --operators fem uno --name "runtime-$MODE" --overwrite

echo "== figures =="
$RUN figures all --eval-run table2 --robustness-run robustness --severity-run severity

echo
echo "done. tables under runs/*/artifacts, figures under results/figures"
$RUN runs
