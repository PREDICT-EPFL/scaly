#!/bin/sh
# unit differential of the replaced functions: baseline C against variant $1.
# CC_ defaults to zig with the board's core so the generated instructions match the board build.
set -e
here=$(cd "$(dirname "$0")" && pwd); g=$here/../../../generated; c=quadcopter_tracking/solve/scaly_multistage/10
CC_=${CC_:-zig cc -target aarch64-macos -mcpu=cortex_a53 -DNSQ_A53_REFERENCE}
f="-O3 -fno-math-errno -w"
$CC_ $f -I$g/quad-base/$c -DSRC='"quadcopter_piqp_solve.c"' -DP=base -Dquadcopter_piqp_solve_abi=ba -Dquadcopter_piqp_solve=bs -c $here/wrap.c -o $here/base.o
$CC_ $f -I$g/$1/$c -DSRC='"quadcopter_piqp_solve.c"' -DP=new -Dquadcopter_piqp_solve_abi=na -Dquadcopter_piqp_solve=ns -c $here/wrap.c -o $here/new.o
cc -O1 $here/test.c $here/base.o $here/new.o -o $here/test && $here/test
