#!/bin/bash
# in the container: libraries (once) then the benchmark, for two builds of the solver
set -e
lib() { # name target flags
  [ -e /b/$1/lib/libfatrop.a ] && return
  cmake -S /b/blasfeo -B /b/$1-bl -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DTARGET=$2 -DBUILD_SHARED_LIBS=OFF -DBLAS_API=OFF -DBLASFEO_EXAMPLES=OFF \
    -DBLASFEO_HEADERS_INSTALLATION_DIRECTORY=include -DCMAKE_INSTALL_PREFIX=/b/$1 >/dev/null
  cmake --build /b/$1-bl --parallel 8 >/dev/null 2>&1; cmake --install /b/$1-bl >/dev/null
  cmake -S /b/fatrop -B /b/$1-fa -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_WITH_C_INTERFACE=ON -DBUILD_SHARED_LIBS=OFF -DWITH_BUILD_BLASFEO=OFF \
    -Dblasfeo_DIR=/b/$1/share/cmake/blasfeo "-DCMAKE_CXX_FLAGS=$3" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX=/b/$1 >/dev/null
  cmake --build /b/$1-fa --parallel 8 >/dev/null 2>&1; cmake --install /b/$1-fa >/dev/null
}
lib stock ARMV8A_ARM_CORTEX_A76 "" & lib a55 ARMV8A_ARM_CORTEX_A55 "-O3 -mcpu=cortex-a55" & wait
cd /w/nmpc; mkdir -p bin
exe() { # library width compiler flags
  o=bin/$1_w$2_$3; $3 -std=gnu11 -O3 $4 -fno-math-errno -Igen_w$2 -Igen_w$2/libraries/0 -I/b/$1/include bench.c gen_w$2/shot_fatrop.c gen_w$2/libraries/0/shot_fatrop_extern.c \
    -L/b/$1/lib -lfatrop -lblasfeo -lstdc++ -lm -lpthread -o $o
}
exe stock 1 gcc "" & exe stock 2 gcc "" & exe a55 1 gcc -mcpu=cortex-a55 & exe a55 2 gcc -mcpu=cortex-a55 & exe a55 2 clang -mcpu=cortex-a55 & wait
O="oracles/shot_base.c oracles/shot_grad.c oracles/shot_jac.c oracles/shot_hess_lower.c oracles/shot_bounds.c"
for c in gcc clang; do $c -std=gnu11 -DIPM -O3 -mcpu=cortex-a55 -ffp-contract=fast -fno-math-errno -Wall -Wno-unused $X -I. bench.c $O -lm -lpthread -o bin/ipm_$c & done; wait
