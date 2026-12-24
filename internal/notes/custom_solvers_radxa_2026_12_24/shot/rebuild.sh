#!/bin/bash
# rebuild.sh NAME [lanes] : check on the Mac (every 4th solve), export, build with both compilers, time on the board
cd "$(dirname "$0")"
d=nmpc/$1; w=${2:-1}; [ -d $d ] && rm -r $d
uv run --project ../../../.. check_nipm.py 4 > results/check_$1.txt 2>&1 & uv run --project ../../../.. export_nipm.py $d $w 2>&1 | tail -2 & wait; cat results/check_$1.txt | tail -3
wc -lc $d/shot_ipm.c; grep -h "define.*WORKSPACE_BYTES" $d/*.h; docker exec hh-radxa /w/nmpc/build_nipm.sh $1; ./push.sh nmpc/bin/$1_gcc nmpc/bin/$1_clang; ./board_solve.sh $1_gcc $1_clang
