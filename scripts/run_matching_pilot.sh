#!/bin/bash
# Caltech-5V rate 0.5 seed 42: cycle consistency / mutual filter pilots. Metrics and logs only.
cd "$(dirname "$0")/.."
OUT=outputs/matching_pilot
mkdir -p "$OUT"
run() {
  name=$1; shift
  OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 .venv/Scripts/python.exe scripts/train_paper_mvdot.py \
    --data datasets/caltech5v.pt --experiment-dir "$OUT/$name" --aligned-rate 0.5 --seed 42 \
    --warmup-epochs 200 --epochs 100 --batch-size 256 --center-init paired --kmeans-restarts 10 \
    --posterior-bandwidth plan --no-checkpoint "$@" > "$OUT/log_$name.txt" 2>&1
  echo "$name exit $?"
}
run cycle_s42 --cycle-consistency on &
run mutual_s42 --match-filter mutual &
run both_s42 --cycle-consistency on --match-filter mutual &
wait
