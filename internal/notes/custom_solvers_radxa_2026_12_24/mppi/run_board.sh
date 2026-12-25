#!/bin/bash
# From the Mac: copy everything to the board, then run the parts named as arguments and fetch their output.
cd "$(dirname "$0")"
o=(-o ConnectTimeout=5)
host=${BOARD:?set BOARD to the ssh address of the board}
COPYFILE_DISABLE=1 tar cf - --no-xattrs --exclude '*.c' bin gpu env.sh on_board.sh | ssh "${o[@]}" $host 'mkdir -p /root/mppi && tar xmf - -C /root/mppi' || exit 1
ssh "${o[@]}" $host 'test -d /root/mppi/sysroot' || COPYFILE_DISABLE=1 tar czf - --no-xattrs sysroot | ssh "${o[@]}" $host 'tar xzmf - -C /root/mppi'
for p in "$@"; do ssh "${o[@]}" $host "CC=$CC bash /root/mppi/on_board.sh $p"; done
mkdir -p results && scp -q "${o[@]}" "$host:/root/mppi/out/*" results/
