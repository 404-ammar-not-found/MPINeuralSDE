#!/bin/bash
# One priority-ordered queue over every remaining shard, so no slot idles between stages.
#
# The earlier per-stage launcher (one pool per lambda) serialised on a
# barrier per lambda: the last MPINeuralSDE of one stage holds six slots empty for ~50 min
# while it finishes. Measured shard costs are 30 / 63 / 91 / 111 min for
# NeuralSDE / +phys / +MIC / MPINeuralSDE at 3000 epochs on two threads, so that barrier is
# expensive. Here every shard is one line of one job file, ordered by scientific priority
# first and longest-first within a priority, and a single `xargs -P` pool drains it.
#
#   JOBS=jobs.txt SLOTS=7 bash scripts/run_queue.sh
#
# Job line: <tag> <variant> <seed> <lambda_phys|-> [extra run_extrapolation.py args...]
#   e.g. "fixed8 MPINeuralSDE 0 0.01 --fixed-data --n-traj 8"
# Resume is by artefact: a shard whose .json exists is skipped, so re-running is free and a
# killed queue restarts where it stopped.
set -u
cd "$(dirname "$0")/.."
JOBS=${JOBS:?set JOBS to a job file}
SLOTS=${SLOTS:-7}
EPOCHS=${EPOCHS:-3000}
THREADS=${THREADS:-2}            # CPU threads per shard (OMP/MKL)
DEADLINE=${DEADLINE:-}          # epoch seconds; a shard is not STARTED past it
mkdir -p runs/queue/logs

run_one() {
  tag=$1; cell=$2; seed=$3; lam=$4; shift 4; extra="$*"
  slug=$(echo "$cell" | tr '+' '_')
  out="runs/$tag"; base="$out/${slug}.s${seed}"
  mkdir -p "$out/ledgers" "$out/logs"
  [ -f "$base.json" ] && { echo "SKIP $tag $cell s$seed"; return 0; }
  # Refuse to START work that cannot finish before the deadline. Half-finished shards write
  # nothing (the runner checkpoints only at the end), so a late start is pure waste and,
  # worse, occupies a slot a finishable shard could use.
  # Measured on 3000 epochs / 2 threads, clean (uncontended) runs.
  case "$cell" in
    MPINeuralSDE)   est=115;; NeuralSDE+MIC) est=95;;
    NeuralSDE+phys) est=70;;  *)             est=35;;
  esac
  if [ -n "${DEADLINE:-}" ] && [ "$(( $(date +%s) + est*60 ))" -ge "$DEADLINE" ]; then
    echo "DEADLINE-SKIP $tag $cell s$seed (needs ${est}m, would overrun)" | tee -a runs/queue/status.txt
    return 0
  fi
  lp=""; [ "$lam" != "-" ] && lp="--lambda-phys $lam"
  # shellcheck disable=SC2086
  OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" "${PYTHON:-python3}" scripts/run_extrapolation.py \
    --epochs "$EPOCHS" --seeds "$seed" --cells "$cell" $lp \
    --weighting pinned_phys --n-ics 32 --n-paths 32 $extra \
    --out "$base.json" --ledger "$out/ledgers/${slug}.s${seed}.md" \
    > "$out/logs/${slug}.s${seed}.log" 2>&1
  echo "EXIT=$? $tag $cell s$seed lam=$lam" | tee -a runs/queue/status.txt
}
export -f run_one; export EPOCHS DEADLINE THREADS
xargs -P "$SLOTS" -L 1 bash -c 'run_one "$@"' _ < "$JOBS"
echo "QUEUE_DONE $(date -u +%FT%TZ)" | tee -a runs/queue/status.txt
