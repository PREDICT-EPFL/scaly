#!/bin/bash
# board_solve.sh BIN... : every recorded solve on one core of the board
./ssh_board.sh "cd /root/hh/nmpc; . ../perf.sh; for b in $*; do cool; echo \"== \$b\"; taskset -c 1 bin/\$b solve; done; state"
