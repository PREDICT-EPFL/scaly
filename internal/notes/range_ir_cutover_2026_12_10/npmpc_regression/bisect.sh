#!/usr/bin/env bash
# Usage: bash bisect.sh GOOD BAD OUT_DIR [CUTOFF_NS]
# Check both endpoints first and compare the generated C across the reported boundary.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
good=$(git rev-parse "$1^{commit}")
bad=$(git rev-parse "$2^{commit}")
out=$(realpath -m "$3")
cutoff=${4:-225000}
mapfile -t revisions < <(git rev-list --first-parent --reverse "$good..$bad")
revisions=("$good" "${revisions[@]}")
test "$(git rev-parse "${revisions[1]}^1")" = "$good"

lo=0
hi=$((${#revisions[@]} - 1))
while ((hi - lo > 1)); do
  mid=$(((hi + lo) / 2))
  rev=$(git rev-parse --short "${revisions[mid]}")
  run="$out/bisect-$rev"
  if [[ ! -f "$run/sweep.summary.csv" ]]; then
    bash "$here/sweep.sh" "$rev" "$run" npmpc 200 1
  fi
  ns=$(awk -F, '
    NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
    $col["runtime_status"] == "ok" { print $col["runtime_ns"]; exit }
  ' "$run/sweep.csv")
  test -n "$ns"
  printf '%s %s ns\n' "$rev" "$ns"
  if awk -v ns="$ns" -v cutoff="$cutoff" 'BEGIN { exit !(ns < cutoff) }'; then
    lo=$mid
  else
    hi=$mid
  fi
done
git show -s --format='%h %s' "${revisions[lo]}" "${revisions[hi]}"
