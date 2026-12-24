#!/bin/bash
# full updates, then both loops in real time, on the board
cd "$(dirname "$0")"
./ssh_board.sh 'cd /root/hh/nmpc; . ../perf.sh
B=bin/nipm_v4_clang; cool; echo "== choice"; taskset -c 1 $B choice; for T in 1 2 3 4; do cool; $B update $T; done; state
run() { cool; echo "== $1 $2 outer cores $3 shared $4 which $6"; CALLS=$2.bin bin/$1 loops $3 $4 $5 $6; state; }
for b in ipm_clang nipm_v4_clang; do run $b replay_5_50 1 0 140 3; run $b replay_5_50 1 1 140 3; run $b replay_10_50 2 0 80 3; run $b replay_20_50 2 0 50 3; done
run nipm_v4_clang replay_5_50 1 0 140 1; run nipm_v4_clang replay_5_50 1 0 140 2' 
