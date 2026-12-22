#!/bin/sh
# Run board batches one after another: wait until the Pi is idle, start, wait, pull, check, analyze.
# usage: queue.sh BATCH...   (each already planned; RESUME=1 when the batch is already running on the board)
# While a batch runs, one ssh session blocks on the runner's process id. Logging in every
# 20 seconds to poll made the memory-heavy blocks that overlapped a login about 15% slower.
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
cd "$root" || exit 1
b() { uv run benchmarks/board/board.py "$@" 2>&1 | grep -v setlocale; }
busy() {
  "$here/board.sh" 'pgrep -af "[r]un.sh board|[t]askset|[.]/profile" >/dev/null && echo busy && exit 0
    a=$(awk "/^cpu /{print \$5, \$2+\$3+\$4+\$5+\$6+\$7+\$8}" /proc/stat); sleep 2
    b=$(awk "/^cpu /{print \$5, \$2+\$3+\$4+\$5+\$6+\$7+\$8}" /proc/stat)
    echo "$a $b" | awk "{ if ((\$3-\$1)/(\$4-\$2) < 0.9) print \"busy\"; else print \"idle\" }"' 2>/dev/null || echo unreachable
}
for batch in "$@"; do
  while [ -z "$RESUME" ] && [ "$(busy)" != idle ]; do
    "$here/board.sh" 'p=$(pgrep -f "[r]un.sh board" | head -1); [ -n "$p" ] && tail --pid="$p" -f /dev/null' >/dev/null 2>&1
    sleep 20
  done
  if [ -z "$RESUME" ]; then
    b push "$batch" | tail -1
    b start "$batch"
    sleep 10
  fi
  while :; do
    "$here/board.sh" 'p=$(pgrep -f "[r]un.sh board" | head -1); [ -n "$p" ] && tail --pid="$p" -f /dev/null' >/dev/null 2>&1
    s=$(b status "$batch"); case "$s" in *idle*) break ;; esac
    sleep 60
  done
  echo "$batch: $s"
  b pull "$batch" | tail -1
  b check "$batch" | tail -2
  b analyze "$batch" | tail -30
done
