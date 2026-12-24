#!/bin/bash
# proflib.sh NAME [n] : profile build without inlining across procedures, then shares by function on the board
cd "$(dirname "$0")"
docker exec hh-radxa bash -c "cd /w/nmpc; clang -std=gnu11 -O3 -mcpu=cortex-a55 -ffp-contract=fast -fno-math-errno -w -I. -g -DNIPM -I$1 bench.c \$(sed 's/^static inline void \([a-z_A-Z0-9]*\)_raw(/static __attribute__((noinline)) void \1_raw(/' $1/shot_ipm.c > $1/prof.c; echo $1/prof.c) -lm -lpthread -o bin/prof_$1"
./push.sh nmpc/bin/prof_$1; ./prof.sh prof_$1 ${2:-18}
