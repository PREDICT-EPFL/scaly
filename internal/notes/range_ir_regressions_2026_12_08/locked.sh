#!/usr/bin/env bash
set -euo pipefail
lock=~/.scaly-measuring
until awk 'NR == 1 { exit !($1 <= 2) }' /proc/loadavg &&
  (set -o noclobber; printf 'range-ir-611 %s\n' "$1" > "$lock") 2>/dev/null
do
  sleep 5
done
trap 'rm "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
date -Is
cat /proc/loadavg
"$@"
date -Is
