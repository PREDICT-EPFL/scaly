#!/bin/sh
# Run a planned batch from its own directory.
set -eu

cpu=3
policy=/sys/devices/system/cpu/cpu$cpu/cpufreq

read_file() {
  if [ -r "$1" ]; then
    cat "$1" 2>/dev/null || printf unknown
  else
    printf unknown
  fi
}

optional() {
  if command -v "$1" >/dev/null 2>&1; then
    "$@" 2>/dev/null || printf unknown
  else
    printf unknown
  fi
}

field() {
  key=$1
  shift
  printf '%s\t%s\n' "$key" "$("$@" | tr '\n\t' '; ' | sed 's/;*$//')"
}

swap_used() {
  if [ -r /proc/meminfo ]; then
    awk '/^SwapTotal:/ {total=$2} /^SwapFree:/ {print total-$2}' /proc/meminfo
  else
    printf unknown
  fi
}

sensors() {
  field freq_khz read_file "$policy/scaling_cur_freq"
  field max_khz read_file "$policy/scaling_max_freq"
  field governor read_file "$policy/scaling_governor"
  field time_in_state read_file "$policy/stats/time_in_state"
  field temp_millic read_file /sys/class/thermal/thermal_zone0/temp
  field throttled optional vcgencmd get_throttled
  field loadavg read_file /proc/loadavg
  field swap_kib swap_used
}

inventory() {
  printf 'runner_mode\t%s\n' "$1"
  field uname uname -a
  field cpu_model optional sed -n -E '/^(model name|Hardware|Model|CPU implementer|CPU part)/p' /proc/cpuinfo
  field governor read_file "$policy/scaling_governor"
  for key in cpuinfo_min_freq cpuinfo_max_freq scaling_min_freq scaling_max_freq; do
    field "$key" read_file "$policy/$key"
  done
  field meminfo read_file /proc/meminfo
  field swapon optional swapon --show
  field perf_event_paranoid read_file /proc/sys/kernel/perf_event_paranoid
  field rsync optional command -v rsync
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum cells/*/*
  else
    shasum -a 256 cells/*/*
  fi
}

run_blocks() {
  mode=$1
  mkdir -p results failures
  if [ ! -f inventory.tsv ]; then
    inventory "$mode" > inventory.tmp
    mv inventory.tmp inventory.tsv
  fi
  failed=0
  tab=$(printf '\t')
  while IFS="$tab" read -r block cell arm sample warmup calls limit; do
    if [ -d "results/$block" ]; then
      printf 'skip %s\n' "$block"
      continue
    fi
    scratch=$(mktemp -d "failures/$block.XXXXXX")
    dest="$PWD/$scratch"
    sensors > "$dest/before.tsv"
    if (
      cd "cells/$cell"
      if [ "$mode" = board ]; then
        exec timeout -k 5 "$limit" taskset -c "$cpu" "./$arm" "$sample" "$warmup" "$calls" "$dest/output.bin"
      else
        exec timeout -k 5 "$limit" "./$arm" "$sample" "$warmup" "$calls" "$dest/output.bin"
      fi
    ) </dev/null > "$dest/result.json" 2> "$dest/stderr"; then
      sensors > "$dest/after.tsv"
      mv "$scratch" "results/$block"
      printf 'done %s\n' "$block"
    else
      status=$?
      sensors > "$dest/after.tsv"
      printf '%s\n' "$status" > "$dest/exit_status"
      printf 'failed %s (%s)\n' "$block" "$status" >&2
      failed=1
    fi
  done < manifest.tsv
  return "$failed"
}

case "${1:-}" in
  start)
    for tool in flock setsid nohup timeout taskset; do command -v "$tool" >/dev/null; done
    # The detached child inherits this lock. The kernel releases it on exit or crash.
    exec 9>runner.lock
    if ! flock -n 9; then
      printf 'already running\n'
      exit 0
    fi
    setsid nohup sh ./run.sh board </dev/null >>runner.log 2>&1 &
    printf 'started\n'
    ;;
  board)
    run_blocks board
    ;;
  local)
    if ! mkdir local.lock 2>/dev/null; then
      printf 'already running\n'
      exit 0
    fi
    trap 'rmdir local.lock' EXIT
    trap 'exit 1' HUP INT TERM
    run_blocks local
    ;;
  status)
    done_count=0
    failed_count=0
    for block in results/*; do
      if [ -d "$block" ]; then done_count=$((done_count + 1)); fi
    done
    for block in failures/*/exit_status; do
      if [ -f "$block" ]; then failed_count=$((failed_count + 1)); fi
    done
    state=idle
    if [ -d local.lock ]; then
      state=running
    elif [ -f runner.lock ] && ! flock -n runner.lock true; then
      state=running
    fi
    printf '%s/%s blocks done, %s failed attempts, %s\n' "$done_count" "$(awk 'END {print NR}' manifest.tsv)" "$failed_count" "$state"
    ;;
  *)
    printf 'usage: sh run.sh start|local|status\n' >&2
    exit 2
    ;;
esac
