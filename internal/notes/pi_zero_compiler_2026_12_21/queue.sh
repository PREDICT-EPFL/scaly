#!/bin/sh
# Run board batches one after another: wait until the Pi is idle, start, wait, pull, check, analyze.
# usage: queue.sh BATCH...   (each already planned; RESUME=1 when the batch is already running on the board)
# While a batch runs, one ssh session blocks on the runner's process id. Logging in every
# 20 seconds to poll made the memory-heavy blocks that overlapped a login about 15% slower.
# A failed upload is retried five times and then the batch is skipped. An unreachable board is
# waited for without limit, so a laptop sleep does not skip anything.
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
# 0 when the batch directory is on the board, 1 when the board answers and it is not, 255 when unreachable
uploaded() { "$here/board.sh" "test -d scaly-bench/$1" 2>/dev/null; }
for batch in "$@"; do
  while [ -z "$RESUME" ] && [ "$(busy)" != idle ]; do
    "$here/board.sh" 'p=$(pgrep -f "[r]un.sh board" | head -1); [ -n "$p" ] && tail --pid="$p" -f /dev/null' >/dev/null 2>&1
    sleep 20
  done
  if [ -z "$RESUME" ]; then
    tries=0
    while :; do
      b push "$batch" | tail -1
      uploaded "$batch"; state=$?
      [ "$state" -eq 0 ] && break
      [ "$state" -eq 1 ] && tries=$((tries + 1))
      [ "$tries" -ge 5 ] && break
      sleep 30
    done
    if [ "$state" -ne 0 ]; then echo "$batch: SKIPPED, upload failed five times"; continue; fi
    b start "$batch"
    sleep 10
  fi
  while :; do
    "$here/board.sh" 'p=$(pgrep -f "[r]un.sh board" | head -1); [ -n "$p" ] && tail --pid="$p" -f /dev/null' >/dev/null 2>&1
    s=$(b status "$batch"); case "$s" in *idle*) break ;; esac
    uploaded "$batch"; [ $? -eq 1 ] && break
    sleep 60
  done
  case "$s" in *idle*) ;; *) echo "$batch: SKIPPED, batch directory missing on the board"; continue ;; esac
  echo "$batch: $s"
  b pull "$batch" | tail -1
  b check "$batch" | tail -2
  b analyze "$batch" | tail -30
done
