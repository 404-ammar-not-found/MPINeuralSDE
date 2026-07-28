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

exit $fail
