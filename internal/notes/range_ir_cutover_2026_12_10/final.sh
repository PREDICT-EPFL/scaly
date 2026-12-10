#!/usr/bin/env bash
# Compare origin/main and HEAD in clean worktrees on la015.
# Usage: final.sh OUT_DIR [REPEATS]
set -euo pipefail

out=$(realpath -m "$1")
repeats=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
branch=$(git -C "$here" rev-parse --show-toplevel)
cd "$branch"
test "$(hostname)" = la015
test ! -e "$out"
mkdir -p benchmarks/results "$out"
work=$(mktemp -d "$branch/benchmarks/results/range-ir-final.XXXXXX")
git rev-parse origin/main > "$out/main.revision"
git rev-parse HEAD > "$out/range.revision"

exec > >(tee "$out/run.log") 2>&1
date -Is
printf 'Scratch directory: %s\n' "$work"
lock_start=$SECONDS
until (set -o noclobber; echo "range-ir-final pid:$$ out:$out" > ~/.scaly-measuring) 2>/dev/null; do
  printf 'Waiting for measurement lock at %s\n' "$(date -Is)"
  sleep 60
done
trap 'rm ~/.scaly-measuring' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'Lock wait: %ss\n' "$((SECONDS - lock_start))"

export SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc CXX=clang++ OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
unset PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT SCALY_LANES SCALY_VECTOR_WIDTH SCALY_STUDY_RANGE_IR

# Reuse installed dependencies and problem inputs. New builds and caches stay in the scratch directory.
shared_cache=${XDG_CACHE_HOME:-$HOME/.cache}/scaly
export XDG_CACHE_HOME="$work/cache" UV_CACHE_DIR="$work/cache/uv"
export SCALY_MAROS_MESZAROS_DIR="$XDG_CACHE_HOME/scaly/maros_meszaros"
mkdir -p "$XDG_CACHE_HOME/scaly"
for dependency in gbench solvers maros_meszaros; do
  if [[ -d "$shared_cache/$dependency" ]]; then
    cp -a --reflink=auto "$shared_cache/$dependency" "$XDG_CACHE_HOME/scaly/"
  fi
done

setup_start=$SECONDS
for route in default range; do
  revision=main
  if [[ $route == range ]]; then revision=range; fi
  git worktree add --detach "$work/$route-checkout" "$(cat "$out/$revision.revision")"
  (
    cd "$work/$route-checkout"
    uv sync --locked
    test -z "$(git status --porcelain)"
  )
done
printf 'Checkout and sync: %ss\n' "$((SECONDS - setup_start))"

load_start=$SECONDS
until awk -v load="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN { exit !(load <= 2) }'; do
  printf 'Waiting for load at %s: %s\n' "$(date -Is)" "$(cat /proc/loadavg)"
  sleep 30
done
printf 'Load wait: %ss\n' "$((SECONDS - load_start))"
start=$SECONDS
date -Is
cat /proc/loadavg
gcc --version | head -1
clang --version | head -1

in_route() (
  local route=$1
  shift
  cd "$work/$route-checkout"
  export SCALY_CACHE_DIR="$work/$route/jit"
  export SCALY_PIQP_AMD="$work/$route/piqp/piqp_amd"
  date -Is
  cat /proc/loadavg
  set -x
  taskset -c 3 uv run --project "$PWD" --no-sync "$@"
)

routes=(default range)
cells=(chain:3,5,9 chain_jac:3,5,9 race_cars:5,50,400 race_cars_jac:5,50,400 npmpc:6,12,200 npmpc_jac:6,12,200
  npmpc_decoder:16,64,256 npmpc_decoder_jac:16,64,256 unbumpercars:2,8,32)
for cell in "${cells[@]}"; do
  workload=${cell%:*}
  IFS=, read -r -a sizes <<< "${cell#*:}"
  for size in "${sizes[@]}"; do
    for route in "${routes[@]}"; do
      csv="$work/$route/sweep/$workload-$size.csv"
      in_route "$route" benchmarks/run.py sweep --workloads "$workload" --sizes "$size" \
        --backends scaly --repetitions "$repeats" --compile-timeout 900 --headline --boost off --out "$csv"
      mkdir -p "$out/$route/sweep"
      cp "$csv" "${csv%.csv}.summary.csv" "$csv.provenance.json" "$out/$route/sweep/"
    done
    routes=("${routes[1]}" "${routes[0]}")
  done
done
for route in "${routes[@]}"; do
  in_route "$route" "$here/fatrop.py" "$work/$route/fatrop" --repetitions 5
  mkdir -p "$out/$route/fatrop"
  cp "$work/$route/fatrop/"*.json "$out/$route/fatrop/"
done
routes=("${routes[1]}" "${routes[0]}")
for problem in YAO CVXQP1_M; do
  for route in "${routes[@]}"; do
    piqp="$work/$route/piqp"
    in_route "$route" examples/case_studies/maros_meszaros/benchmark.py --core 3 \
      --work "$piqp" --out "$piqp/$problem/results.md" "$problem"
    mkdir -p "$out/$route/piqp/$problem"
    cp "$piqp/$problem/"{results.md,build.json,timing.json} "$out/$route/piqp/$problem/"
  done
  routes=("${routes[1]}" "${routes[0]}")
done
cat /proc/loadavg
date -Is
printf 'Wall time: %ss\n' "$((SECONDS - start))"
(
  cd "$work/range-checkout"
  uv run --project "$PWD" --no-sync "$here/compare.py" "$out" --final > "$out/compare.md"
)
printf 'Total time: %ss\n' "$((SECONDS - lock_start))"
