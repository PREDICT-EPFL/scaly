#!/bin/bash
# push.sh FILES... : copy to the board's /root/hh
COPYFILE_DISABLE=1 tar --no-xattrs -cf - "$@" | ./ssh_board.sh 'cd /root/hh && tar xmf -'
