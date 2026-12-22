#!/bin/sh
# build each NAME for the board's core and compare its output buffers (three samples, seven failure inputs) with quad-base, running the A53 code under Unicorn; print model cycles, text and stack
cd "$(dirname "$0")"
for n in "$@"; do ./check.sh $n > out.$n.txt 2>&1; ./s paths.py $n >> out.$n.txt 2>&1
  c=$(grep "^$n 0" out.$n.txt | sed "s/.*'cycles': \([0-9]*\).*/\1/"); c1=$(grep "^$n 1" out.$n.txt | sed "s/.*'cycles': \([0-9]*\).*/\1/"); c2=$(grep "^$n 2" out.$n.txt | sed "s/.*'cycles': \([0-9]*\).*/\1/")
  echo "$n cycles $c $c1 $c2 identical $(grep -c identical out.$n.txt)/10 $(python3 sizes.py $n)"; done
