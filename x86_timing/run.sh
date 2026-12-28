#!/bin/bash
# run.sh OUT CC NAME=CHECKOUT ...: time the C of several compiler versions with one C compiler, and the first against itself for the noise.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); project=$(dirname "$here"); mkdir -p "$1"; export REBUILD_BENCH=$(cd "$1" && pwd); cc=$2; shift 2
cells=(oscillating_masses/solve/scaly_dense:3,10,20 oscillating_masses/solve/scaly_multistage:20 quadcopter_tracking/solve/scaly_multistage:10 npmpc/hess/scaly:6,12 npmpc_decoder/hess/scaly:64 piqp_random_mpc/solve/scaly_multistage:4 dense_both/product/scaly:0,1 dense_mapped/product/scaly:0,5,6 product/*/scaly:1,2,3)
bench() { uv run --no-sync --with piqp --project "$project" "$here/bench.py" "$@"; }
lscpu | grep -E "Model name|^CPU\(s\)|L1d|L2|L3|Flags" | sed -E 's/(Flags: *).*(avx512f|avx2).*/\1... \2/'; uname -r; $cc --version | head -1
arms=()
for arm in "$@"; do
  arms+=("${arm%%=*}")
  bench gen "${arm%%=*}" "${arm#*=}" "${cells[@]}" --unlock --targets "$cc" --jobs "$(nproc)" || true  # the 21-state sample fails to converge with every compiler
done
cp -r "$REBUILD_BENCH/arms/${arms[0]}" "$REBUILD_BENCH/arms/again"
bench time mac "${arms[0]}" again "${arms[@]:1}" --cells "${cells[@]}" --unlock --cpu "$cc" --rounds "${ROUNDS:-5}" --warm 20 --calls 40 --changed main --out "$cc"
uv run --no-project python -c 'import json, os, pathlib
for p in sorted(pathlib.Path(os.environ["REBUILD_BENCH"], "arms").glob("*/arm.json")):
  m = json.loads(next(p.parent.rglob("meta.json")).read_text()); print(p.parent.name, [m[k] for k in m if k.startswith("flags_")])'
