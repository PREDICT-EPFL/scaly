#!/bin/sh
set -eu

idle() {
  if pgrep -af '[r]un.sh board'; then
    echo "Timing batch active on the Pi" >&2
    exit 2
  fi
}

case=$1 sample=$2 name=$3 period_a=$4 period_b=$5 window_ms=$6 windows=$7 seed=$8
idle
mkdir -p results
mkdir "results/$name"
dest="$PWD/results/$name"
cd "$case"
sha256sum profile > "$dest/profile.sha256"
printf '%s\n' "$case $sample $name $period_a $period_b $window_ms $windows $seed" > "$dest/schedule.txt"
idle
timeout -k 2 150 taskset -c 3 ./profile "$sample" 1000 "$window_ms" "$windows" "$seed" "$period_a" "$period_b" "$dest/hits.bin" > "$dest/windows.jsonl"
if [ "$case" != selftest ]; then
  for arm in baseline once trace; do
    idle
    if [ "$arm" = baseline ]; then
      timeout -k 2 15 taskset -c 3 ./baseline "$sample" 0 1 "$dest/$arm.bin" > "$dest/$arm.json" 2> "$dest/$arm.log"
    else
      timeout -k 2 15 taskset -c 3 "./$arm" "$sample" "$dest/$arm.bin" > "$dest/$arm.json" 2> "$dest/$arm.log"
    fi
  done
  cmp "$dest/baseline.bin" "$dest/once.bin"
  cmp "$dest/once.bin" "$dest/trace.bin"
fi
printf 'done %s\n' "$name"
