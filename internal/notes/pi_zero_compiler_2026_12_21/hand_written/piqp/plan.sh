#!/bin/sh
# plan.sh BATCH BASE CANDIDATE PAIRS SEED: freeze one board batch (nothing is sent to the board)
root=$(cd "$(dirname "$0")/../../../../.." && pwd); cd "$root" && uv run benchmarks/board/board.py plan "$1" "$2" "$3" --pairs "$4" --seed "$5" --warmup-ms 500 --calls 64 --timeout 30 2>&1 | tail -1
