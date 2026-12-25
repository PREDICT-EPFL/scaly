#!/bin/bash
# ssh_board.sh COMMAND: run it on the board named by BOARD, for example BOARD=root@radxa.local
exec ssh "${BOARD:?set BOARD to the ssh address of the board}" "$@"
