#!/usr/bin/env bash
# Runs run.sh for every pair of the GCCs in AVX10_GCCS and the Clangs in AVX10_CLANGS (paths separated by spaces).
here=$(cd "$(dirname "$0")" && pwd)
for gcc in $AVX10_GCCS; do
  for clang in $AVX10_CLANGS; do
    AVX10_GCC=$gcc AVX10_CLANG=$clang "$here/run.sh"
  done
done
