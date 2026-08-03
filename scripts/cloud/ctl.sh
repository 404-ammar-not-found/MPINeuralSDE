#!/usr/bin/env bash
# ctl.sh -- laptop side. One script, subcommands, no provider SDK required.
#
#   ctl.sh push    ship a committed SHA to the box and start bootstrap.sh in tmux
#   ctl.sh status  print STATUS.json once (stage, elapsed, GBP spent vs budget)
#   ctl.sh watch   poll status; warn at 50%/80%, and stop shouting only when you kill it
#   ctl.sh pull    rsync runs/ and the cloud ledger back to the laptop
#   ctl.sh abort   graceful stop: finish the run in flight, sync, exit
#   ctl.sh kill    KILL SWITCH: power the box off now, then destroy it
#   ctl.sh reconcile  append the pulled cloud ledger rows into RESULTS_LEDGER.md
#
# There is deliberately no `launch`: you rent the box by hand in the provider UI.
# Marketplace instance selection (host reliability score, disk, bandwidth, bid price)
# is a judgement call, and wrapping it in a script would add a provider CLI dependency
# for the one step where you should be looking at what you are buying.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck disable=SC1091
source "$HERE/config.env"

SSH="ssh -p ${SSH_PORT:-22} -i ${SSH_KEY:-$HOME/.ssh/id_ed25519} -o StrictHostKeyChecking=accept-new $SSH_HOST"
STATE="${WORK:-/workspace}/state"

die() { echo "ctl: $*" >&2; exit 1; }

cmd_push() {
  local sha dirty
  sha="$(git -C "$ROOT" rev-parse HEAD)"
  dirty="$(git -C "$ROOT" status --porcelain -- mpinde | head -1)"
  # §8.1: a reported number must trace to a committed SHA. Shipping the working
  # tree produces runs whose `git_sha` names code that never existed anywhere. The
  # ledger cannot tell the difference, so the refusal has to live here.
  if [[ -n "$dirty" && "${ALLOW_DIRTY:-0}" != "1" ]]; then
    die "mpinde/ is dirty or untracked -- commit it first, or set ALLOW_DIRTY=1 and accept that every run produced is 8.1-inadmissible.
first dirty path: $dirty"
  fi
  echo "ctl: shipping $sha"
  git -C "$ROOT" archive --format=tar.gz -o /tmp/mpinde-src.tar.gz "$sha" mpinde scripts
  $SSH "mkdir -p ${WORK:-/workspace}/mpinde $STATE"
  scp -P "${SSH_PORT:-22}" -i "${SSH_KEY:-$HOME/.ssh/id_ed25519}" \
      /tmp/mpinde-src.tar.gz "$SSH_HOST:/tmp/"
  # No --strip-components: the archive's paths are already the ones both sides expect.
  # `git archive <sha> mpinde scripts` emits `mpinde/...` and `scripts/cloud/...`, so a
  # plain extract puts the package at $WORK/mpinde (bootstrap.sh's REPO) and this script's
  # own bootstrap at $WORK/scripts/cloud/bootstrap.sh. Stripping one component moved both --
  # bootstrap.sh landed at $WORK/cloud/ and mpinde's contents at $WORK/ -- so the tmux
  # command below ran a file that did not exist, and `ctl push` still printed "started" and
  # exited 0 because a tmux session whose command dies leaves nothing to notice.
  $SSH "tar xzf /tmp/mpinde-src.tar.gz -C ${WORK:-/workspace} && \
        echo $sha > $STATE/GIT_SHA && rm -f $STATE/ABORT"
  # env is passed explicitly rather than by shipping config.env: config.env holds
  # nothing secret today, but it is the file that will hold a token tomorrow.
  $SSH "tmux new-session -d -s mpinde \
      'WORK=${WORK:-/workspace} RATE_USD_PER_HOUR=$RATE_USD_PER_HOUR USD_PER_GBP=${USD_PER_GBP:-1.3357} \
       BUDGET_GBP=$BUDGET_GBP WORKERS=${WORKERS:-1} SYNC_INTERVAL=${SYNC_INTERVAL:-300} \
       RUN_CMD=\"$RUN_CMD\" bash ${WORK:-/workspace}/scripts/cloud/bootstrap.sh'"
  echo "ctl: started. now: $0 watch"
}

_fmt_status() {
  python3 -c '
import json,sys
try: s=json.load(sys.stdin)
except Exception: print("no STATUS.json yet"); sys.exit(0)
pct = 100*s["spent_gbp"]/s["budget_gbp"] if s["budget_gbp"] else 0
bar = "#"*int(pct/5) + "."*(20-int(pct/5))
print(f'"'"'{s["heartbeat_utc"]}  {s["stage"]:12s} [{bar}] GBP {s["spent_gbp"]:.2f}/{s["budget_gbp"]:.2f} ({pct:.0f}%)  {s["elapsed_h"]:.2f}h  sha={s["git_sha"][:8]}'"'"')
sys.exit(2 if pct>=80 else 1 if pct>=50 else 0)'
}

cmd_status() { $SSH "cat $STATE/STATUS.json 2>/dev/null" | _fmt_status || true; }

cmd_watch() {
  while :; do
    local rc=0
    cmd_status || rc=$?
    (( rc >= 2 )) && printf '\a*** 80%% OF BUDGET SPENT -- ctl.sh abort, or ctl.sh kill ***\n'
    $SSH "ls $STATE/DONE.json $STATE/ERROR.json $STATE/BUDGET.json 2>/dev/null" | while read -r f; do
      echo "ctl: sentinel $f"; $SSH "cat $f"
    done
    sleep 60
  done
}

cmd_pull() {
  mkdir -p "$ROOT/mpinde/runs"
  rsync -az --info=progress2 -e "ssh -p ${SSH_PORT:-22} -i ${SSH_KEY:-$HOME/.ssh/id_ed25519}" \
    "$SSH_HOST:${WORK:-/workspace}/mpinde/runs/" "$ROOT/mpinde/runs/"
  echo "ctl: pulled. now: $0 reconcile"
}

# The cloud box appends to its own ledger file (pass ledger=runs/RESULTS_LEDGER.cloud.md
# to core.ledger.open_run) so two machines never append to the same file. Rows are
# append-only and never edited (§8.7), so merging is concatenation of data rows --
# order carries no meaning, each row is keyed by its own run directory.
cmd_reconcile() {
  local cloud="$ROOT/mpinde/runs/RESULTS_LEDGER.cloud.md"
  [[ -f "$cloud" ]] || die "no $cloud -- run pull first"
  grep '^| ' "$cloud" | grep -v '^| *---' | tail -n +2 >> "$ROOT/mpinde/RESULTS_LEDGER.md"
  echo "ctl: appended $(grep -c '^| ' "$cloud") rows. Review the diff, then commit runs/ and the ledger together."
}

cmd_abort() { $SSH "touch $STATE/ABORT"; echo "ctl: ABORT set; box finishes the current run then powers off."; }

cmd_kill() {
  $SSH "poweroff" 2>/dev/null || true
  echo "ctl: powered off. GPU billing has stopped; the DISK has not been released."
  case "${PROVIDER:-manual}" in
    vast)   echo "ctl: destroy with:  vastai destroy instance ${INSTANCE_ID:-<id>}" ;;
    runpod) echo "ctl: destroy with:  runpodctl remove pod ${INSTANCE_ID:-<id>}" ;;
    *)      echo "ctl: destroy the instance in the provider UI now." ;;
  esac
}

case "${1:-}" in
  push|status|watch|pull|reconcile|abort|kill) "cmd_$1" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
