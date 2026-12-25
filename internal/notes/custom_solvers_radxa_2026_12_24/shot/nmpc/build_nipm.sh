#!/bin/bash
# in the container: build_nipm.sh DIR... : the solver generated in nmpc/DIR, with both compilers
cd /w/nmpc; F="-std=gnu11 -O3 -mcpu=cortex-a55 -ffp-contract=fast -fno-math-errno -w -I. $X"
for d in "$@"; do for c in gcc clang; do ( s=$(date +%s); $c $F -DNIPM -I$d bench.c $d/shot_ipm.c -lm -lpthread -o bin/${d}_$c; echo $d $c $(($(date +%s)-s)) s ) & done; done; wait
