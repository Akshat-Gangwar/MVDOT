#!/bin/bash
# Rate-0.0 stability anchor + anchor-view prediction. Usage: EXTRA="..." run_rate0_anchor.sh OUTDIR SEED...
cd "$(dirname "$0")/.."
OUT=$1; shift
THREADS=${THREADS:-8}
mkdir -p "$OUT"
run() {
  name=$1; data=$2; seed=$3
  OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS .venv/Scripts/python.exe scripts/train_paper_mvdot.py \
    --data "$data" --experiment-dir "$OUT/${name}_s${seed}" --aligned-rate 0.0 --seed "$seed" \
    --warmup-epochs 200 --epochs 100 --batch-size 256 --center-init paired --kmeans-restarts 10 \
    --posterior-bandwidth plan --unpaired-init anchor --unaligned-prediction anchor --no-checkpoint $EXTRA \
    > "$OUT/log_${name}_s${seed}.txt" 2>&1
  echo "${name}_s${seed} exit $?"
}
for seed in "$@"; do
  run caltech datasets/caltech5v.pt "$seed" &
  run cub datasets/cub.pt "$seed" &
done
wait
