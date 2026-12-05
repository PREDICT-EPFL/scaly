#!/usr/bin/env bash
# Issue 570's measurements: the December Range IR grid (Fatrop M = 6 stage Hessian, products, Gram,
# Unbumpercars C = 8), then five fresh-process runs of example 1's lowering-time ratio on CPU 3.
# Usage: study.sh MAIN_CHECKOUT OUT_DIR, from the clean checkout of the measured revision, with
# SCALY_STUDY_EXPECTED_MAIN and SCALY_STUDY_EXPECTED_HEAD set as run.sh requires.
set -euo pipefail

main=$(realpath "$1")
out=$(realpath -m "$2")
here=$(cd "$(dirname "$0")" && pwd)

bash "$here/../range_ir_schedule_2026_12/run.sh" full "$main" "$out/full"

lock=~/.scaly-measuring
( set -o noclobber; printf 'range-ir-570 lowering pid:%s out:%s\n' "$$" "$out" > "$lock" )
trap 'rm "$lock"' EXIT
mkdir -p "$out/lowering"
node="tests/integration/test_sparse_products.py::test_mpc_weighted_normal_equations_and_gram_derivatives[coordinates]"
for run in 1 2 3 4 5; do
  taskset -c 3 uv run --no-sync python "$here/lowering_time.py" "$node" > "$out/lowering/$run.json"
  grep '"ratio"' "$out/lowering/$run.json"
done
