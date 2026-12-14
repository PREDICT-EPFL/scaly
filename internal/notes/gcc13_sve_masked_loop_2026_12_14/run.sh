#!/bin/sh
# Usage: ./run.sh <compiler and flags>, on an AArch64 Linux host with qemu-aarch64 installed.
# Runs masked_loop.c under 128-bit and 256-bit SVE.
set -e
binary=$(mktemp)
"$@" "$(dirname "$0")/masked_loop.c" -o "$binary"
for bytes in 16 32; do
  printf 'SVE %s bits: ' $((bytes * 8))
  qemu-aarch64 -cpu max,sve-default-vector-length=$bytes "$binary" | tail -1
done
