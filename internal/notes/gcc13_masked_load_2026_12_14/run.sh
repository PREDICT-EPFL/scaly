#!/bin/sh
# Usage: ./run.sh <compiler and flags>
# On AArch64 Linux with qemu-aarch64, runs masked_load.c under 128-, 256- and 512-bit SVE.
# Elsewhere, runs it natively: build with -march=x86-64-v4 on an AVX-512 host.
set -e
binary=$(mktemp)
"$@" "$(dirname "$0")/masked_load.c" -o "$binary"
if [ "$(uname -m)" = aarch64 ] && command -v qemu-aarch64 >/dev/null; then
  for bytes in 16 32 64; do
    echo "SVE $((bytes * 8)) bits:"
    qemu-aarch64 -cpu max,sve-default-vector-length=$bytes "$binary" || true
  done
else
  "$binary" || true
fi
