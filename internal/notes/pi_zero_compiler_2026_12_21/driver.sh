#!/bin/sh
# Run the batches listed in queue.txt one after another, top line first. A line is "<batch>",
# "<batch> resume" (already running on the board), or "<study dir> <batch>" for a batch planned
# in another worktree. Reorder by rewriting queue.txt (write a new file and move it into place).
here=$(cd "$(dirname "$0")" && pwd)
while line=$(head -1 "$here/queue.txt") && [ -n "$line" ]; do
  tail -n +2 "$here/queue.txt" > "$here/queue.tmp" && mv "$here/queue.tmp" "$here/queue.txt"
  set -- $line
  dir=$here
  case "$1" in /*) dir=$1; shift ;; esac
  resume=
  [ "$2" = resume ] && resume=1
  echo "== $(date '+%m-%d %H:%M:%S') $line" >> "$here/batches/driver.log"
  RESUME=$resume "$dir/queue.sh" "$1" >> "$here/batches/driver.log" 2>&1
  echo "$line" >> "$here/queue.done"
done
echo "== $(date '+%m-%d %H:%M:%S') queue empty" >> "$here/batches/driver.log"
