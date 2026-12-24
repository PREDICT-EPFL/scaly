#!/bin/sh
# Runs in the arm64 Ubuntu 26.04 container, from cpu/. bench_<compiler>_<N>
set -e
mkdir -p ../bin /tmp/o
one() {
  cc=$1; n=$2; d=/tmp/o/$cc$n; mkdir -p $d; : > $d/list.h
  for v in f64_w1 f64_w2 f32_w1 f32_w4; do
    s=scaly_$v
    if [ -d ../gen/$n/$v ]; then
      $cc -O3 -mcpu=cortex-a55 -fno-math-errno -Dmppi_update=$s -Dmppi_update_abi=${s}_abi -c ../gen/$n/$v/mppi_update.c -o $d/$s.o
      case $v in f64*) t="'d'";; *) t="'f'";; esac
      echo "X($s, $t)" >> $d/list.h
    fi
  done
  $cc -O3 -mcpu=cortex-a55 -ffp-contract=fast -Wall -c kernels.c -o $d/kernels.o
  $cc -O3 -mcpu=cortex-a55 -DSCALY_LIST="\"$d/list.h\"" -Wall bench.c $d/*.o -static -lm -lpthread -o ../bin/bench_${cc}_$n
}
for cc in gcc clang; do for n in 256 1024 4096 16384; do one $cc $n & done; done; wait
for cc in gcc clang; do cp /tmp/o/${cc}256/kernels.o /tmp/o/k_$cc.o; $cc -O3 -mcpu=cortex-a55 -Wall bench.c /tmp/o/k_$cc.o -static -lm -lpthread -o ../bin/bench_${cc}_any; done
ls -la ../bin
