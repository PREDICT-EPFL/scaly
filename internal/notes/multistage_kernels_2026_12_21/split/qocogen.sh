#!/bin/bash
# QOCOGEN in QOCO's standard form, M = 2 and 4, T = 10, 20, 76 and 116: generate (system python3 with qocogen 1.7.5),
# cross-compile every file in parallel and record its time, link bench_e7 (QOCO's 1e-7) and bench_e6 (1e-6, as PIQP),
# then on the board time both and sample them with perf, per symbol. A case already compiled is not compiled again:
# ldl.c alone takes 939 s at M = 4, T = 20 and 49 min at T = 116.
set -e
source "$(dirname "$0")/env.sh"
Q=$RESULTS/qocogen
mkdir -p "$Q/board"
for M in 2 4; do for T in 10 20 76 116; do
  v=qocogen_M${M}_T${T}; d=$Q/generated/$v; b=$Q/build/$v
  [ -f "$d/ldl.c" ] || python3 "$HERE/gen_qocogen.py" $M $T
  if [ ! -f "$b/obj/ldl.o" ]; then
    mkdir -p "$b/obj"; rm -f "$b/compile_times.txt"
    for f in qoco_custom ldl kkt cone utils; do
      ( s=$(date +%s%N); $CC_A53 -I"$d" -DDISABLE_PRINTING -Wno-implicit-function-declaration -c "$d/$f.c" -o "$b/obj/$f.o" \
        && echo "$f $(( ($(date +%s%N) - s) / 1000000 ))e-3" >> "$b/compile_times.txt" ) &
    done
    wait
  fi
  for e in 7 6; do
    Qe=""; if [ $e = 6 ]; then Qe=-DQEPS=1e-6; fi
    $CC_A53 -I"$METRIC" -I"$d" -DDISABLE_PRINTING $Qe -c "$HERE/adapter_qocogen.c" -o "$b/adapter_e$e.o"
    $CC_A53 -I"$METRIC" "$METRIC/bench.c" "$b/adapter_e$e.o" "$b"/obj/{qoco_custom,ldl,kkt,cone,utils}.o -static -lm -o "$b/bench_e$e"
  done
  ssh $BOARD "mkdir -p ms_split/qocogen/$v" && scp -q "$b/bench_e7" "$b/bench_e6" $BOARD:ms_split/qocogen/$v/
  ssh $BOARD "$board_prelude
    cd ms_split/qocogen/$v
    for e in 7 6; do
      echo tol=e\$e; taskset -c 3 ./bench_e\$e ${REPS:-100} x_e\$e.bin
      taskset -c 3 perf record -q -e cycles:u -c 20000 -o perf_e\$e.data ./bench_e\$e 30 >/dev/null
      perf report -i perf_e\$e.data --stdio --sort sym -q 2>/dev/null | sed 's/^/perf_e'\$e' /'
    done
    $board_epilogue" > "$Q/board/$v.txt"
  echo "$v: $(grep solve_ns_median "$Q/board/$v.txt" | tr '\n' ' ')"
done; done
