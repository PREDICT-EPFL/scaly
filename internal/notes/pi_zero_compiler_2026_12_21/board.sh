#!/bin/sh
# ssh to the Pi with the boards key and this study's own known_hosts file
here=$(cd "$(dirname "$0")" && pwd)
exec ssh -i /Users/tudoroancea/dev/scaly-boards/keys/boards_ed25519 -o IdentitiesOnly=yes -o IdentityAgent=none -o BatchMode=yes -o ConnectTimeout=8 -o UserKnownHostsFile="$here/known_hosts" -o SetEnv=LC_ALL=C ubuntu@10.55.0.2 "$@"
