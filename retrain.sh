#!/usr/bin/env bash
# One command retrains the full study — every run behind results/ — and re-derives the
# evaluation artefacts from the fresh checkpoints:
#
#     bash retrain.sh                 # knobs: SLOTS (default 7), THREADS (2), EPOCHS (3000)
#
# This is the EXPENSIVE path (reproduce.sh is the cheap one: it rebuilds the paper from the
# shipped results/ in minutes).  The job list is not hand-written: scripts/build_jobs.py
# inverts the argv recorded in every shipped run's meta.json back into run_queue.sh job
# lines and asserts they cover exactly the shard JSONs in results/arms/ — 280 jobs,
# hundreds of CPU-hours (≈ 3–5 days wall-clock at SLOTS=7 on a modern CPU).  Everything
# lands in the gitignored runs/, never in results/.  Resume is free: a shard whose JSON
# exists is skipped, so a killed queue restarts where it stopped.
#
# Determinism scope (README.md, Determinism): seeds pin every random stream, so a
# rerun on the same hardware and library stack reproduces the shipped numbers; a different
# CPU/BLAS reproduces the paper's conclusions, not bit-identical floats.
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
if ! $PY -c "import mpinde" >/dev/null 2>&1; then
    echo "== bootstrapping .venv (first run only)"
    python3 -m venv .venv
    $PY -m pip install --quiet torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
    $PY -m pip install --quiet -r requirements-lock.txt
    $PY -m pip install --quiet -e . --no-deps
fi

echo "== job file from the shipped runs' recorded argv"
mkdir -p runs
$PY scripts/build_jobs.py --out runs/jobs_full.txt

echo "== training queue (runs/queue/status.txt tracks progress; safe to kill and re-run)"
JOBS=runs/jobs_full.txt SLOTS="${SLOTS:-7}" THREADS="${THREADS:-2}" EPOCHS="${EPOCHS:-3000}" \
    PYTHON="$PY" bash scripts/run_queue.sh

echo "== derived artefacts from the fresh checkpoints (the documented eval commands, on runs/)"
run() { echo "== $*"; $PY "$@"; }
mkdir -p runs/derived
run scripts/eval_transient.py --tag lam0.01 --lam-label 0.01 --reuse-tag conv3000 \
    --runs-root runs --out runs/derived/transient_lam0.01.json
run scripts/eval_transient.py --tag conv3000 --lam-label 1.0 \
    --runs-root runs --out runs/derived/transient_conv3000.json
run scripts/eval_gnorm.py --tag lam0.01 --reuse-tag conv3000 \
    --runs-root runs --out runs/derived/gnorm_lam0.01.json
run scripts/probe_support_occupancy.py \
    --config runs/extrap.MPINeuralSDE-4033bdca050c-0/config.json \
    --out runs/derived/support_occupancy.json
run scripts/eval_drift_recovery.py --runs-root runs --out runs/derived/drift_recovery.json
run scripts/eval_residual_diag.py --runs-root runs --out runs/derived/diag_residual.json
run scripts/eval_extrap_shells.py --runs-root runs --filter box0.5 \
    --shells 0.25 0.5 0.75 1.0 1.5 --out runs/derived/extrap_shells_box0.5.json
run scripts/eval_extrap_decompose.py --runs-root runs --filter box0.5.L200 \
    --shells 0.25 0.5 0.75 1.0 1.5 --out runs/derived/extrap_decompose_box0.5.json
run scripts/eval_six_axis.py --runs-root runs --out-dir runs/derived/six_axis \
    --workers "${SLOTS:-7}" --threads "${THREADS:-2}"

echo "== headline statistics from the retrained shards (compare with the shipped Table 1)"
run scripts/sweep_report.py --arm 0.01=runs/lam0.01 --arm 0.1=runs/lam0.1 \
    --arm 1.0=runs/conv3000 --arm 10=runs/lam10 --reuse runs/conv3000 --reuse runs/lam0.01

echo
echo "Retraining complete: runs/ now mirrors results/ (run dirs, arm shards, runs/derived/)."
echo "Compare against the shipped artefacts with the commands in reproduce.sh, or rebuild"
echo "the paper from the retrained copy by pointing those commands at runs/."
