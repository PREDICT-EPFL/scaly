#!/bin/sh
# Usage: run.sh CC [FLAGS...]. Builds main.c with gcc and gather2.c with the given command.
# Put the optimization level before -fno-slp-vectorize: Clang's driver lets a later -O re-enable it.
set -e
here=$(dirname "$0")
out=$(mktemp -d)
trap 'rm -r "$out"' EXIT
gcc -O0 -c "$here/main.c" -o "$out/main.o"
"$@" -c "$here/gather2.c" -o "$out/g.o"
gcc "$out/main.o" "$out/g.o" -o "$out/r"
"$out/r"
