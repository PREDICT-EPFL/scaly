PY=hh/src/holohover_simulator/python-sim/.venv/bin/python
{ while read n a b c d; do for r in 0 1; do for f in 0 200; do echo $n $f 200 $a $b $c $d $r; done; done; done <<X
all20_0ms 5 0 0 0
all20_40ms 5 4 0 0
all20_80ms 5 8 0 0
all20_120ms 5 12 0 0
all20_160ms 5 16 0 0
all5_140ms 20 14 0 0
o5_140ms_i50 20 14 2 1
o10_80ms_i50 10 8 2 1
o20_50ms_i50 5 5 2 1
o20_120ms_i50 5 12 2 1
o20_50ms_i100 5 5 1 1
X
} | OMP_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false xargs -P 8 -L 1 $PY loops_sim.py 2>&1 | grep -v shot_nlp
