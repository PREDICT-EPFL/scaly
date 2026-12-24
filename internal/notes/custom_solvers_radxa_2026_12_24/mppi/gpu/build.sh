#!/bin/sh
set -e
gcc -O3 -mcpu=cortex-a55 -Wall bench_gpu.c -o ../bin/bench_gpu -lEGL -lGLESv2 -lgbm -lm
gcc -O3 -mcpu=cortex-a55 -Wall bench_vk.c -o ../bin/bench_vk -lvulkan -lm
gcc -O3 -mcpu=cortex-a55 -Wall bench_cl.c -o ../bin/bench_cl -lOpenCL -lm
mkdir -p spv
spirv() { (printf '#version 310 es\n%s\n' "$2"; sed 's/uint(GROUPS)/GROUPS/' $1) > /tmp/$3.comp; glslangValidator -V --quiet --target-env vulkan1.0 /tmp/$3.comp -o spv/$3.spv && spirv-opt -O spv/$3.spv -o spv/$3.spv; }
spirv combine.comp "layout(constant_id = 0) const uint GROUPS = 1u;" combine
for v in "1 0 0 1" "1 0 1 1" "1 0 1 0" "4 0 0 1" "4 0 1 1" "4 0 2 1" "4 1 0 1" "4 1 1 1" "4 1 2 1" "2 1 0 1" "2 1 1 1"; do set -- $v
  spirv rollout.comp "#define P $1
#define HALF $2
#define DRAW $3
#define SHEAR $4" rollout_$1$2$3$4
done
