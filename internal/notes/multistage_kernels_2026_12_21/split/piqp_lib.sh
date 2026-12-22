#!/bin/bash
# Build PIQP v0.7.0 for the Cortex-A53 with the study's timers: $RESULTS/piqpc/src/build-a53/{libpiqp.a,interfaces/c/libpiqpc.a}.
set -e
source "$(dirname "$0")/env.sh"
S=$RESULTS/piqpc/src
mkdir -p "$S"
rm -rf "$S/piqp-v0.7.0" "$S/build-a53"
cp -r "$PIQP_SRC" "$S/piqp-v0.7.0"
python3 "$HERE/patch_piqp.py" "$S/piqp-v0.7.0"
cat > "$S/aarch64.cmake" <<CMAKE
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER $TOOLCHAIN/aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER $TOOLCHAIN/aarch64-linux-gnu-g++)
set(CMAKE_ASM_COMPILER $TOOLCHAIN/aarch64-linux-gnu-gcc)
set(CMAKE_AR $TOOLCHAIN/aarch64-linux-gnu-ar)
set(CMAKE_RANLIB $TOOLCHAIN/aarch64-linux-gnu-ranlib)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
CMAKE
cmake -S "$S/piqp-v0.7.0" -B "$S/build-a53" -DCMAKE_TOOLCHAIN_FILE="$S/aarch64.cmake" -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_C_FLAGS=-mcpu=cortex-a53 -fno-math-errno" "-DCMAKE_CXX_FLAGS=-DEIGEN_MPL2_ONLY -mcpu=cortex-a53 -fno-math-errno" \
  -DEigen3_DIR="$EIGEN3_DIR" -Dblasfeo_DIR="$BLASFEO_DIR" -DBUILD_C_INTERFACE=ON -DBUILD_WITH_BLASFEO=ON -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_PYTHON_INTERFACE=OFF -DBUILD_MATLAB_INTERFACE=OFF \
  -DBUILD_OCTAVE_INTERFACE=OFF -DBUILD_WITH_TEMPLATE_INSTANTIATION=ON > "$S/cfg.log"
cmake --build "$S/build-a53" -j 6 > "$S/bld.log"
ls "$S/build-a53/libpiqp.a" "$S/build-a53/interfaces/c/libpiqpc.a"
