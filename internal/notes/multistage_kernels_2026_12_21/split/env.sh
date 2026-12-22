# The paths the split scripts share, sourced by each. RESULTS receives everything they write; the
# other four are local installs, named here by the paths the study used: change them elsewhere.
ROOT=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
HERE=$ROOT/internal/notes/multistage_kernels_2026_12_21/split
METRIC=$ROOT/internal/notes/multistage_kernels_2026_12_21/metric
RESULTS=${RESULTS:-$ROOT/benchmarks/results/multistage_split_2026_12_22}
CC_A53="aarch64-linux-gnu-gcc -O3 -mcpu=cortex-a53 -fno-math-errno"   # GCC 13.3, as every Scaly build of the study
TOOLCHAIN=${TOOLCHAIN:-/tools/Xilinx/Vitis/2024.2/gnu/aarch64/lin/aarch64-linux/bin}
# BLASFEO 0.1.4.3 built with TARGET=ARMV8A_ARM_CORTEX_A53 (an install prefix), Eigen 3.4's CMake package, PIQP v0.7.0's source
BLASFEO_DIR=${BLASFEO_DIR:?set BLASFEO_DIR to a BLASFEO 0.1.4.3 install built for ARMV8A_ARM_CORTEX_A53}
EIGEN3_DIR=${EIGEN3_DIR:?set EIGEN3_DIR to the share/eigen3/cmake folder of an Eigen install}
PIQP_SRC=${PIQP_SRC:?set PIQP_SRC to a PIQP v0.7.0 source tree}
# libpiqpc.a of the same PIQP without timers, to measure what the timers cost
PIQP_PLAIN=${PIQP_PLAIN:?set PIQP_PLAIN to libpiqpc.a cross-built for the A53 without the timers}
BOARD=rpi0
# on the board: core 3 at a fixed 1 GHz, once the load average reads 0
board_prelude='set -e; for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee $g >/dev/null; done
  sudo sysctl -q kernel.perf_event_paranoid=1
  while [ "$(cut -d" " -f1 /proc/loadavg | cut -d. -f1)" -gt 0 ]; do sleep 5; done'
board_epilogue='echo "freq=$(cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_cur_freq) $(vcgencmd measure_temp) $(vcgencmd get_throttled)"'
