#!/usr/bin/env bash
# Final ablation on fresh seeds 5-9 (seeds 42 and 1-4 were used during development).
#
#   base      paper-faithful Eq. (28) stacked spherical k-means, one random start
#   restarts  Eq. (28) with 10 k-means++ restarts                       (CUB only)
#   full      paired barycenter init, 10 restarts, geometry fallback at rate 0
#
# Every run shares identity F_m, paired priors in L_sm, plan bandwidth, batch 256,
# 200 warm-up and 100 joint epochs, and writes metrics + log only (--no-checkpoint).
# Finished runs are skipped, so the script can simply be rerun after an interruption.
#
# usage: bash scripts/run_final_ablation.sh [all|cub|caltech5v]   (from the repository root)
#        CUB alone took about 15 minutes on a 16-core laptop CPU with CUB_JOBS=15;
#        Caltech-5V adds roughly 6 hours.
# env:   PYTHON (default .venv/Scripts/python.exe or .venv/bin/python)
#        CUB_JOBS=4 CUB_THREADS=1 CALTECH_JOBS=6 CALTECH_THREADS=2
set -u
DATASETS="${1:-all}"
case "$DATASETS" in all|cub|caltech5v) ;; *) echo "usage: $0 [all|cub|caltech5v]"; exit 2;; esac
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/Scripts/python.exe ]; then PYTHON="$ROOT/.venv/Scripts/python.exe"; else PYTHON="$ROOT/.venv/bin/python"; fi
fi
OUT="experiments/diagnostics/final_20261104"
TMP="outputs/final_ablation_runs"
mkdir -p "$OUT/cub" "$OUT/caltech5v" "$TMP"
export PYTHON ROOT OUT TMP PYTHONUNBUFFERED=1

run_one() {
  # args: DATASET NAME TRAIN-ARGS...
  local dataset="$1" name="$2"; shift 2
  local dest="$OUT/$dataset" run="$TMP/${dataset}_$name"
  if [ -f "$dest/metrics_$name.csv" ]; then echo "skip $dataset/$name"; return 0; fi
  rm -rf "${run:?}" "${run:?}.log"
  "$PYTHON" scripts/train_paper_mvdot.py --data "datasets/$dataset.pt" --experiment-dir "$run" \
    --batch-size 256 --warmup-epochs 200 --epochs 100 --posterior-bandwidth plan --no-checkpoint "$@" \
    > "$run.log" 2>&1
  local status=$?
  if [ $status -eq 0 ] && [ -f "$run/metrics.csv" ]; then
    cp "$run/metrics.csv" "$dest/metrics_$name.csv" && cp "$run.log" "$dest/log_$name.txt"
    echo "done $dataset/$name $(date +%H:%M)"
  else
    cp "$run.log" "$dest/FAILED_log_$name.txt" 2>/dev/null
    echo "FAILED $dataset/$name (exit $status)"
  fi
  rm -rf "${run:?}" "${run:?}.log"
}
export -f run_one

BASE="--center-init stacked --kmeans-restarts 1"
RESTARTS="--center-init stacked --kmeans-restarts 10"
FULL="--center-init paired --kmeans-restarts 10 --unpaired-init geometry"
jobs_for() {
  # args: DATASET CONFIG...
  local dataset="$1"; shift
  for rate in 1.0 0.5 0.0; do for seed in 5 6 7 8 9; do for config in "$@"; do
    case "$config" in base) flags="$BASE";; restarts) flags="$RESTARTS";; full) flags="$FULL";; esac
    echo "$dataset ${config}_s${seed}_rate$rate --aligned-rate $rate --seed $seed $flags"
  done; done; done
}

echo "start $(date) ($DATASETS)"
if [ "$DATASETS" != cub ]; then
  ( export OMP_NUM_THREADS="${CALTECH_THREADS:-2}" MKL_NUM_THREADS="${CALTECH_THREADS:-2}"
    jobs_for caltech5v full base | xargs -P "${CALTECH_JOBS:-6}" -L 1 bash -c 'run_one "$@"' _ ) &
fi
if [ "$DATASETS" != caltech5v ]; then
  ( export OMP_NUM_THREADS="${CUB_THREADS:-1}" MKL_NUM_THREADS="${CUB_THREADS:-1}"
    jobs_for cub full base restarts | xargs -P "${CUB_JOBS:-4}" -L 1 bash -c 'run_one "$@"' _ ) &
fi
wait
echo "finished $(date): $(ls "$OUT"/cub/metrics_*.csv 2>/dev/null | wc -l)/45 CUB, $(ls "$OUT"/caltech5v/metrics_*.csv 2>/dev/null | wc -l)/30 Caltech-5V, $(ls "$OUT"/*/FAILED_* 2>/dev/null | wc -l) failed"
