#!/bin/bash
# PIQP C++ with kkt_solver = sparse_multistage, M = 2 and 4, T = 10, 20, 76 and 116 (after piqp_lib.sh):
# write each case's data, cross-compile bench (timed, -DLATSUM) and bench_plain (PIQP_PLAIN), run both on the board.
set -e
source "$(dirname "$0")/env.sh"
P=$RESULTS/piqpc
for M in 2 4; do uv run "$HERE/gen_piqp_c.py" $M 10 20 76 116; done
L=$P/src/build-a53
BF=$BLASFEO_DIR/lib/libblasfeo.a
mkdir -p "$P/board"
for d in "$P"/generated/piqpms_M*_T*/; do
  d=${d%/}; v=$(basename "$d"); b=$P/build/$v; mkdir -p "$b"
  $CC_A53 -I"$P/src/piqp-v0.7.0/interfaces/c/include" -I"$METRIC" -I"$d" -c "$HERE/adapter_piqp.c" -o "$b/adapter.o"
  $CC_A53 -DLATSUM -I"$METRIC" "$METRIC/bench.c" "$b/adapter.o" "$L/interfaces/c/libpiqpc.a" "$L/libpiqp.a" "$BF" -static -lstdc++ -lm -o "$b/bench"
  $CC_A53 -I"$METRIC" "$METRIC/bench.c" "$b/adapter.o" "$PIQP_PLAIN" "$BF" -static -lstdc++ -lm -o "$b/bench_plain"
  ssh $BOARD "mkdir -p ms_split/piqp/$v" && scp -q "$b/bench" "$b/bench_plain" $BOARD:ms_split/piqp/$v/
  ssh $BOARD "$board_prelude
    cd ms_split/piqp/$v; taskset -c 3 ./bench ${REPS:-100} x.bin; echo plain; taskset -c 3 ./bench_plain ${REPS:-100}
    $board_epilogue" > "$P/board/$v.txt"
  scp -q $BOARD:ms_split/piqp/$v/x.bin "$P/board/$v.x.bin"
  echo "$v: $(grep -m1 solve_ns_median "$P/board/$v.txt")"
done
