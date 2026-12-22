#!/bin/sh
# rebuild nsq-dev, check sample 0, print a function's cycles and the code around the first line matching a pattern: try.sh FUNC PATTERN [LINES]
cd "$(dirname "$0")"; python3 make.py nsq-dev $FLAGS >/dev/null; SAMPLES=0 ./check.sh nsq-dev | cut -c1-60; ./s sim.py nsq-dev 0 --funcs | grep "$1"
[ -n "$2" ] && L=$(grep -nF "$2" ../../generated/nsq-dev/quadcopter_tracking/solve/scaly_multistage/10/quadcopter_piqp_solve.c | head -1 | cut -d: -f1) && ./s hot.py nsq-dev $L | head -${3:-45}
