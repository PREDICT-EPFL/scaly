#!/bin/sh
# Usage: run.sh CC [FLAGS...]. Builds main.c with gcc and gather2.c with CC at -O2.
set -e
here=$(dirname "$0")
out=$(mktemp -d)
trap 'rm -r "$out"' EXIT
gcc -O0 -c "$here/main.c" -o "$out/main.o"
"$@" -O2 -c "$here/gather2.c" -o "$out/g.o"
gcc "$out/main.o" "$out/g.o" -o "$out/r"
"$out/r"
