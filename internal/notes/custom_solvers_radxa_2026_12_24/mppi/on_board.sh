#!/bin/bash
# Runs on the board from /root/mppi. Each part takes about a minute: info, cpu, scale, threads, quality, gpu.
# Holds the CPU and GPU at their top clocks while it runs and restores the governors afterwards.
cd "$(dirname "$0")"; mkdir -p out
cpu=/sys/devices/system/cpu/cpufreq/policy0/scaling_governor
gpu=$(ls -d /sys/class/devfreq/*gpu* 2>/dev/null | head -1)
was_cpu=$(cat $cpu); was_gpu=$([ -n "$gpu" ] && cat $gpu/governor)
restore() { echo $was_cpu > $cpu; [ -n "$gpu" ] && echo $was_gpu > $gpu/governor; }
trap restore EXIT
echo performance > $cpu; [ -n "$gpu" ] && echo performance > $gpu/governor
vk() { cool; (. ./env.sh; ./bin/bench_vk gpu/spv "$@" 2>&1 | grep -v conformant); }
cl() { cool; (. ./env.sh; ./bin/bench_cl gpu "$@" 2>&1 | grep -v "Rusticl warning"); }
state() { echo "# cpu $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq) kHz, gpu $([ -n "$gpu" ] && cat $gpu/cur_freq) Hz, temp $(cat /sys/class/thermal/thermal_zone*/temp | tr '\n' ' ')"; }
cool() { while [ $(cat /sys/class/thermal/thermal_zone0/temp) -gt 48000 ]; do sleep 1; done; }
gl() { cool;  (. ./env.sh; ./bin/bench_gpu gpu "$@" 2>&1 | grep -v uninitialized); }
state
case $1 in
info) uname -a; ls -l /dev/dri; dmesg | grep -iE "panfrost|mali" | tail; cat $gpu/available_frequencies; INFO=1 gl 1024 1 0 0 0;;
cpu) for cc in gcc clang; do for n in 256 1024; do echo "== $cc"; ./bin/bench_${cc}_$n $n 1 "" 1; done; echo "== $cc 768"; ./bin/bench_${cc}_any 768 1 neon_ 1; done;;
scale) for n in 4096 16384; do ./bin/bench_${CC:-clang}_$n $n 1 "" 2; done; ./bin/bench_${CC:-clang}_any 65536 1 neon_ 1;;
threads) for n in 256 1024 4096 16384 65536; do for t in 2 4; do ./bin/bench_${CC:-clang}_any $n $t neon_f 0.4; done; done;;
noskip) for n in 256 1024; do ./bin/bench_${CC:-clang}_any $n 1 neon_f 0.5 noskip; done;;
quality) for n in 256 1024; do QUALITY=50 ./bin/bench_${CC:-clang}_any $n 1 neon_f; done; QUALITY=20 gl 1024 1 0 1 0; QUALITY=20 gl 1024 2 1 1 1;;
gpu) for n in 1024 16384; do for v in "1 0 0 0" "1 0 0 1" "1 0 1 0" "1 0 1 1" "2 0 1 0" "2 0 1 1" "4 0 1 1" "2 1 0 0" "2 1 0 1" "2 1 1 0" "2 1 1 1" "4 1 1 0" "4 1 1 1" "4 1 0 1"; do gl $n $v 0.5 spin; done; done;;
gpuscale) for n in 256 1024 4096 16384 65536; do for v in ${V:-"1:0:1:0" "4:1:1:1" "4:1:0:1"}; do for w in spin finish; do gl $n ${v//:/ } 0.5 $w; done; done; done;;
vk) for n in 256 16384; do for v in "1 0 0 1" "1 0 1 1" "4 0 0 1" "4 0 2 1" "2 1 0 1" "4 1 0 1" "4 1 1 1" "4 1 2 1"; do vk $n $v 0.5 fence; done; vk $n 4 1 0 1 0.5 spin; done; QUALITY=10 vk 1024 4 1 2 1; QUALITY=10 vk 1024 4 1 0 1;;
cl) for n in 256 16384; do for v in "0 0" "0 2" "1 0" "1 2"; do cl $n $v 0.5; done; done; PROFILE=1 cl 256 1 2 0.3; PROFILE=1 cl 16384 1 0 0.3; QUALITY=10 cl 1024 1 2; QUALITY=10 cl 1024 1 0;;
gpufix) for n in 256 16384; do for d in 0 1 2; do for j in "" 1; do (export ${j:+CPUJOIN=1} X=1; gl $n 4 1 $d 1 0.5 finish; gl $n 4 1 $d 1 0.5 spin); done; done; done; gl 16384 4 0 2 1 0.5 finish; QUALITY=20 gl 1024 4 1 2 1; QUALITY=20 gl 16384 4 1 2 1;;
big) for v in "gcc neon_f64_u2" "gcc neon_f32" "gcc neon_f32_draw" "clang neon_f16_u2" "clang neon_f16_draw"; do set -- $v; cool; ./bin/bench_$1_any 65536 4 $2 0.4; done; echo "$(state)";;
esac 2>&1 | tee out/$1.txt
state
