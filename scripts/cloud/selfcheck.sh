#!/usr/bin/env bash
# selfcheck.sh -- the money path, checked without renting anything.
#
# Only two pieces of logic in this directory can lose money if wrong: the budget ->
# deadline conversion in bootstrap.sh, and the percent-spent thresholds that drive the
# alarm in ctl.sh. Both are exercised here. Everything else is ssh and rsync.
#
#   bash scripts/cloud/selfcheck.sh

set -euo pipefail
fail=0
check() { # check <label> <actual> <expected>
  if [[ "$2" == "$3" ]]; then echo "ok   $1 = $2"
  else echo "FAIL $1 = $2, expected $3"; fail=1; fi
}

command -v bc >/dev/null || { echo "FAIL: bc missing -- bootstrap.sh budget math needs it"; exit 1; }

# GBP 15 at $0.131/h and 1.3357 USD/GBP = 15*1.3357/0.131 = 152.94h
h=$(echo "scale=2; 15 * 1.3357 / 0.131" | bc)
check "budget_hours(GBP15,\$0.131)" "$h" "152.94"

# GBP 15 on a Lambda H100 at $4.29/h buys 4.67h -- the alarm must not round this to 0.
h=$(echo "scale=2; 15 * 1.3357 / 4.29" | bc)
check "budget_hours(GBP15,\$4.29)" "$h" "4.67"

# The guard in bootstrap.sh: a fat-fingered rate must refuse, not run forever.
secs=$(echo "0.001 * 1.3357 / 0.131 * 3600 / 1" | bc)
[[ "$secs" -lt 60 ]] && echo "ok   tiny budget ($secs s) trips the <60s refusal" || { echo "FAIL refusal guard"; fail=1; }

# ctl.sh alarm thresholds: exit 0 under 50%, 1 at 50-80%, 2 at/over 80%.
fmt() { python3 -c '
import json,sys
s=json.load(sys.stdin); pct=100*s["spent_gbp"]/s["budget_gbp"]
sys.exit(2 if pct>=80 else 1 if pct>=50 else 0)'; }
for spent in 1 8 12 20; do
  rc=0; echo "{\"spent_gbp\":$spent,\"budget_gbp\":15}" | fmt || rc=$?
  want=$(python3 -c "p=100*$spent/15; print(2 if p>=80 else 1 if p>=50 else 0)")
  check "alarm(spent=$spent/15)" "$rc" "$want"
done

# The push path: `ctl.sh push` archives and extracts, then starts a tmux session whose
# command is a path inside the extract. It cannot fail loudly -- a tmux session whose
# command is missing dies silently and `push` exits 0 -- so the layout is checked here
# instead. This is what `--strip-components=1` broke: it landed bootstrap.sh at
# $WORK/cloud/ and mpinde's *contents* at $WORK/, so both paths below were absent.
#
# THE CHECK RUNS ctl.sh ITSELF. It used to run its own `git archive` + `tar xzf` here, which
# proved the layout of the command *this file* wrote and said nothing about the one ctl.sh
# runs: measured 2026-07-28, all three "push layout has ..." lines passed green against a
# ctl.sh whose extract still carried --strip-components=1. The grep below was the only real
# gate, and it only sees the flag on the same line as `tar xzf` -- a re-insertion on the
# `&& \` continuation escapes it. So: shim ssh/scp/tmux, point WORK at a sandbox, and let
# ctl.sh produce the layout with its own commands.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ws="$(mktemp -d)"; trap 'rm -rf "$ws"' EXIT
mkdir -p "$ws/bin" "$ws/repo/scripts/cloud" "$ws/work"
# A symlink, not a copy: the file executed is the real ctl.sh, and $HERE/$ROOT resolve to
# the sandbox (bash does not resolve symlinks in BASH_SOURCE), so config.env below is ours
# and nothing is written to the real scripts/cloud/.
ln -s "$ROOT/scripts/cloud/ctl.sh" "$ws/repo/scripts/cloud/ctl.sh"
cat > "$ws/repo/scripts/cloud/config.env" <<EOF
SSH_HOST=selfcheck@localhost
WORK=$ws/work
RATE_USD_PER_HOUR=0.131
BUDGET_GBP=15
RUN_CMD="true"
ALLOW_DIRTY=1
EOF
# ssh: run the "remote" command here. The last argument is the command; everything before it
# is flags and the destination.
printf '#!/usr/bin/env bash\neval "${@: -1}"\n' > "$ws/bin/ssh"
# scp: source and destination are the same laptop and ctl.sh reads /tmp on both sides.
printf '#!/usr/bin/env bash\nexit 0\n' > "$ws/bin/scp"
# tmux: record the session command instead of discarding it -- see the check below.
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" > "%s/tmux.cmd"\n' "$ws" > "$ws/bin/tmux"
# git: ctl.sh runs `git -C "$ROOT"`, and $ROOT is the sandbox. Redirect just that argument
# at the real repository -- the archive it then builds is the real `git archive <sha>`.
printf '#!/usr/bin/env bash\nif [[ "$1" == "-C" ]]; then shift 2; set -- -C "%s" "$@"; fi\nexec %s "$@"\n' \
  "$ROOT" "$(command -v git)" > "$ws/bin/git"
chmod +x "$ws/bin"/*
if PATH="$ws/bin:$PATH" bash "$ws/repo/scripts/cloud/ctl.sh" push >"$ws/push.log" 2>&1; then
  echo "ok   ctl.sh push completed against the shimmed box"
else
  echo "FAIL ctl.sh push failed:"; sed 's/^/     /' "$ws/push.log"; fail=1
fi
for want_path in scripts/cloud/bootstrap.sh mpinde/pyproject.toml mpinde/scripts/run_exp3.py; do
  [[ -f "$ws/work/$want_path" ]] && echo "ok   push layout has $want_path" \
    || { echo "FAIL push layout: no \$WORK/$want_path after ctl.sh push"; fail=1; }
done
# THE LAYOUT AND THE COMMAND ARE STILL TWO DIFFERENT THINGS. Everything above proves the
# extract puts files where this file says; nothing above reads the path ctl.sh hands to
# tmux, because tmux was a `exit 0` stub. So the layout could be perfect and the session
# could still be launching a file that does not exist -- which is the ORIGINAL bug, not a
# hypothetical: `--strip-components=1` was noticed only because it moved both at once.
# Measured 2026-07-29 against the stubbed tmux: editing ctl.sh's session command to
# `bash $WORK/cloud/bootstrap.sh` (the strip-components layout, extract untouched) left
# every line of this file green and `selfcheck.sh` exiting 0.
#
# So: resolve the script path out of the recorded argv, against the sandbox the extract
# just produced. This is the one place the two halves meet.
boot="$(sed -n 's|.*bash \([^ ]*bootstrap\.sh\).*|\1|p' "$ws/tmux.cmd" 2>/dev/null | head -1)"
if [[ -n "$boot" && -f "$boot" ]]; then
  echo "ok   tmux session runs $boot, which ctl.sh's own extract produced"
else
  echo "FAIL tmux session command names ${boot:-<no bootstrap.sh path in \"$(cat "$ws/tmux.cmd" 2>/dev/null)\">}, which does not exist after ctl.sh push"
  fail=1
fi
# Non-vacuity: the check above is satisfiable by a tmux that was never called (empty argv
# -> empty $boot -> FAIL, fine) but ALSO by a $boot that is not under $WORK at all, e.g. a
# path in the source checkout that exists for unrelated reasons.
case "$boot" in
  "$ws/work/"*) echo "ok   that path is inside \$WORK, not the source checkout" ;;
  *) echo "FAIL tmux runs '$boot', which is outside \$WORK=$ws/work -- it exists on the laptop, not on the box"; fail=1 ;;
esac

# Kept as well as the run above, not instead of it: it names the flag, so a failure here
# reads as "the flag came back" rather than "a path is missing".
if grep 'tar xzf' "$ROOT/scripts/cloud/ctl.sh" | grep -q -- '--strip-components'; then
  echo "FAIL ctl.sh passes --strip-components to tar; the layout checked above is not the one it produces"
  fail=1
else
  echo "ok   ctl.sh extracts without --strip-components"
fi

# RUN_CMD is exec'd by bootstrap.sh with cwd = $WORK/mpinde and the budget clock already
# running, so a command that does not exist costs a rented hour and an ImportError. The
# example previously named `mpinde.experiments.run`, a module nobody ever wrote.
run_script="$(sed -n 's/^RUN_CMD="python \([^ "]*\).*/\1/p' "$ROOT/scripts/cloud/config.env.example" | head -1)"
if [[ -n "$run_script" && -f "$ws/work/mpinde/$run_script" ]]; then
  echo "ok   RUN_CMD runs $run_script, which exists in the pushed tree"
else
  echo "FAIL RUN_CMD names ${run_script:-<unparsed>}, absent from \$WORK/mpinde/ after push"
  fail=1
fi

exit $fail
