# Lowering and optimization

Lowering is the one step from the expression dialect to the program dialect,
described in the [architecture overview](architecture.md#why-two-dialects). This
page shows what the first program looks like and what each optimization pass
then does to it. Every listing is real output. The listings omit some assembly attributes
and show excerpts where indicated.

## What lowering emits

Lowering emits a loop nest for each value that needs storage and evaluates
every other value inside the loop that reads it. A value is stored when it is
an output, when a call, a reduction, a product or a scatter computes it, or when
two operations read it. An elementwise operation read by one other operation is
not stored: its expression goes into that operation's loop at the coordinates it
reads. A transpose, a reshape, a slice or a gather usually stays in place and the
reader indexes the source through it. A matrix product may copy a transpose it
reads several times so the sum or the loop over output columns can read contiguous
memory. Contiguous columns can also let that loop use [vector lanes](#vector-lanes).
For this function

```python
import scaly as sc

@sc.function(sc.arg("x", 8), sc.arg("y", 8), outputs=sc.arg("out"))
def f(x: sc.Expr, y: sc.Expr):
    return (x.sin() + y) * y
```

the program straight after lowering, before any optimization pass, is one loop:

```
prog.module {
  prog.proc @f(%x: memref<8xfloat64>, %y: memref<8xfloat64>, %out: memref<8xfloat64>) {
    prog.for %i_out = 0 to 8 step 1 {kind=global} {
      prog.store prog.mul(prog.add(prog.sin(prog.load %x[%i_out]), prog.load %y[%i_out]), prog.load %y[%i_out]), %out[%i_out] : float64
    }
  }
}
```

Neighbouring axes that every read and the write traverse contiguously share one
loop, so a transposed read keeps one loop per axis and indexes the source at its
strides. The last operation writes straight into the output buffer. A called
function becomes its own procedure and a `prog.call`, and `sc.vmap` becomes a
loop around that call. A value a call reads is stored first, and a contiguous
slice or a reshape it reads becomes a view into existing storage rather than a
copy.

Evaluating a value at its reader trades memory traffic for recomputation when
the reader reads each value more than once[^halide]. Broadcasting is the common
case. Here three sines feed twelve products:

```python
@sc.function(sc.arg("x", 3), sc.arg("y", (4, 3)), outputs=sc.arg("out"))
def f(x: sc.Expr, y: sc.Expr):
    return x.sin() * y
```

```
prog.module {
  prog.proc @f(%x: memref<3xfloat64>, %y: memref<4x3xfloat64>, %out: memref<4x3xfloat64>) {
    %t0 = prog.buffer : memref<3xfloat64, private>
    prog.for %i_t0 = 0 to 3 step 1 {kind=global} {
      prog.store prog.sin(prog.load %x[%i_t0]), %t0[%i_t0] : float64
    }
    prog.for %i_out_0 = 0 to 4 step 1 {kind=global} {
      prog.for %i_out = 0 to 3 step 1 {kind=global} {
        prog.store prog.mul(prog.load %t0[%i_out], prog.load %y[prog.add(prog.mul(%i_out_0, 3), %i_out)]), %out[prog.add(prog.mul(%i_out_0, 3), %i_out)] : float64
      }
    }
  }
}
```

Evaluating the sine in the product's loop would call `sin` twelve times instead
of three, so lowering stores it. The inner loop reads the stored sine by column
and reuses it on every row. The same holds for an operand of a matrix
product that each entry of the result reads again. A value that holds a call
such as `sin`, `exp` or `pow` is evaluated in place only where it is read once,
so the call is never repeated. In a function that `sc.vmap` or `sc.scan` runs
with some arguments the same at every step, work on those arguments alone stays
apart from the rest, so that `hoist_invariant` can run it once before the loop.

A few limits come from lowering rather than from the expression dialect. The
input and output leaves of a function must be `float64`. An unsupported case
raises `LoweringError`. A solver call is not lowered at all. Its plugin renders
the wrapper, and only the oracles it calls go through this page's pipeline.

## Entries no reader uses

A stored dense value can be computed at only the entries its readers use.
Lowering walks back from the outputs and collects, for each value, the entries
that the operations reading it will load. A sparse derivative's recovery is the
common case, where a gather picks the nonzeros of a dense product and leaves the
rest. Here a gather keeps one column of a product:

```python
@sc.function(sc.arg("a", (4, 3)), sc.arg("b", (3, 5)), outputs=sc.arg("out"))
def column(a: sc.Expr, b: sc.Expr):
    return sc.gather(a @ b, [2, 7, 12, 17])
```

```
prog.module {
  prog.proc @column(%a: memref<4x3xfloat64>, %b: memref<3x5xfloat64>, %out: memref<4xfloat64>) {
    %t0 = prog.buffer : memref<4x5xfloat64, private>
    prog.for %i_t0 = 0 to 4 step 1 {kind=global} {
      prog.store 0, %t0[prog.add(2, prog.mul(%i_t0, 5))] : float64
    }
    prog.for %k_t0 = 0 to 3 step 1 {kind=reduce} {
      prog.for %i_t0 = 0 to 4 step 1 {kind=global} {
        prog.store prog.add(prog.load %t0[prog.add(2, prog.mul(%i_t0, 5))], prog.mul(prog.load %a[prog.add(prog.mul(%i_t0, 3), %k_t0)], prog.load %b[prog.add(2, prog.mul(%k_t0, 5))])), %t0[prog.add(2, prog.mul(%i_t0, 5))] : float64
      }
    }
    prog.for %i_out = 0 to 4 step 1 {kind=global} {
      prog.store prog.load %t0[prog.add(2, prog.mul(%i_out, 5))], %out[%i_out] : float64
    }
  }
}
```

The product does 12 multiplications instead of 60. The buffer keeps the
product's full shape, and the entries nobody reads are never written. The same
walk runs through transposes, slices, sums, concatenations and scatters, so a
gather at the end of a chain reaches back to the values it needs.

When the loop cannot reach the entries used by arithmetic on its counter, as it
reaches every fifth entry above, it reads them from a table. That costs a load
per entry and stops the compiler from vectorizing the loop. An axis reduction,
or a product with a vector operand, is still computed only where it is read,
since each entry it skips saves a whole dot product. An elementwise value that
calls a function such as `sin` or `exp` is computed only where it is read when
that skips at least a third of its entries. Every other value, including a
product of two matrices, which is vectorized along its columns when computed
whole, is narrowed only when it needs no table it did not already need.
Otherwise lowering computes the whole value.

Sparse values and the forward-mode helpers that skip known zeros of their seeds
keep computing every entry they store. A known zero in a dense value is not
skipped, so `x * sc.const([1.0, 0.0])` still multiplies both entries when both
are read.

## Loops or scalar code

A small stage function is usually faster as straight-line scalar code than as a
set of three-iteration loops. With the default `auto` policy, a small stage
mapped over a horizon is expanded and then merged into the horizon loop:

```python
@sc.function(sc.arg("x", 3), outputs=sc.arg("y"))
def stage(x):
    return x.sin() * x

@sc.function(sc.arg("xs", 15), outputs=sc.arg("ys"))
def horizon(xs):
    return sc.vmap(stage, 5)(xs.reshape((5, 3))).ravel()
```

```
prog.module {
  prog.proc @horizon(%xs: memref<15xfloat64>, %ys: memref<15xfloat64>) {
    prog.for %v0 = 0 to 5 step 1 {kind=global} {
      %v1 = prog.assign prog.mul(3, %v0) : int64 {declare=True}
      %v2 = prog.assign prog.load %xs[%v1] : float64 {declare=True}
      %v3 = prog.assign prog.load %xs[prog.add(%v1, 1)] : float64 {declare=True}
      %v4 = prog.assign prog.load %xs[prog.add(%v1, 2)] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v2), %v2), %ys[prog.mul(3, %v0)] : float64
      prog.store prog.mul(prog.sin(%v3), %v3), %ys[prog.add(1, prog.mul(3, %v0))] : float64
      prog.store prog.mul(prog.sin(%v4), %v4), %ys[prog.add(2, prog.mul(3, %v0))] : float64
    }
  }
}
```

The horizon loop survives, and the stage body inside it is three scalar
statements. Ending the stage with `return (x.sin() * x).block()` keeps the
stage as a procedure with its own loop:

```
prog.module {
  prog.proc @stage(%x: memref<3xfloat64>, %y: memref<3xfloat64>) {device=host, frame_bytes=4096, input_count=1, lowering="block", scalarize_mode="disabled", sz_w=0, workspace_layout=[]} {
    prog.for %i_y = 0 to 3 step 1 {kind=global} {
      %v0 = prog.assign prog.load %x[%i_y] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v0), %v0), %y[%i_y] : float64
    }
  }
  prog.proc @horizon(%xs: memref<15xfloat64>, %ys: memref<15xfloat64>) {device=host, frame_bytes=4216, input_count=1, lowering="auto", scalarize_mode="disabled", sz_w=0, workspace_layout=[]} {
    %s0 = prog.buffer : memref<15xfloat64, private>
    prog.for %it_t0 = 0 to 5 step 1 {kind=global} {
      prog.call @stage(%xs[prog.mul(3, %it_t0)], %s0[prog.mul(%it_t0, 3)]) {n_in=1, n_out=1, workspace_offsets=[]}
    }
    prog.for %i_ys = 0 to 15 step 1 {kind=global} {
      prog.store prog.load %s0[%i_ys], %ys[%i_ys] : float64
    }
  }
}
```

The expansion is done by the `scalarize` pass. It runs the procedure's loops
at compile time with symbolic values, folding arithmetic as it goes, so a
multiplication by a known zero disappears instead of becoming a statement. This
is partial evaluation[^pe] with every loop bound known.

Expansion also tracks entries known to be zero, including those with a constant
zero factor or a quotient whose numerator is zero. It writes zero to those
entries, including temporaries, without evaluating their arithmetic. Expanding
`sc.const([0, 1]) / sc.const([0, 0])` therefore gives `[0, inf]`, while the loop
form computes `0 / 0` and gives `[nan, inf]`. Under `auto`, this behaviour depends
on where the expression sits and whether its procedure fits the size limits below.

The choice is driven by `Expr.lowering`, a field every expression node carries.
It is `"auto"` unless you set it with `.scalar()` or `.block()`, and it
propagates to the nodes built from the hinted one. The hints of a function's
nodes combine into the policy for its procedure:

| Hint | Effect on the containing procedure |
| --- | --- |
| none | `auto`: expand if the procedure is small and not the entry point, with the exception below for loop bodies |
| `.scalar()` | Expand, ignoring the size limits, including the entry point |
| `.block()` | Keep loops and buffers |

With lanes on, the body of a `scan` or `while_loop` keeps its loops under
`auto` when one of them runs at least 16 floating-point trips and the body is
not also called or mapped elsewhere. The steps of such a loop never share lanes,
so only the loops inside one step can get them.

A `block` hint anywhere in a function wins over `.scalar()`. Under
`auto`, the size limits in `passes/program/scalarize.py` include 4096 scalar
operations per procedure and 16,384 across the program. A procedure expands only when
scalar substitution preserves each store's rounding and conversion. A solver call
also blocks expansion of its caller. A derivative built from a hinted function
inherits the hint, so a scalar stage model gets scalar derivative procedures too.

A hint only chooses between loops and scalar code. Every other pass still runs
on a `.block()` procedure.

The entry point's layout conversions are the exception to keeping its loops.
Procedures read sparse values in row-major order, so an entry point declared
with another layout copies each sparse argument into that order before a call,
and each sparse result out of it after. When the callee expands, its loads and
stores have constant indices. `scalarize` then gives a copy of the callee the
declared layout's indices instead, and the copy loop, its index table and its
temporary disappear. A copy that two calls read stays.

## The pass pipeline

The passes run in the order of `PASS_PIPELINE` in
`src/scaly/passes/program/__init__.py`:

| Pass | What it does |
| --- | --- |
| `hoist_invariant` | Moves work that depends only on broadcast inputs out of a mapped loop |
| `scalarize` | Expands selected procedures into scalar statements and moves the entry point's layout copies into them |
| `fold_tiles` | Shrinks a constant table made of one repeated tile to that tile |
| `fuse_ranges` | Merges expanded stages into their mapped loop and drops unused outputs |
| `prune_procedures` | Removes procedures that nothing calls any more |
| `fold_arith` | Replaces reads of constant buffers with constants and applies identities |
| `unroll_unit_loops` | Removes empty loops and inlines one-iteration loops |
| `fold_arith_after_unroll` | Runs `fold_arith` again on what unrolling exposed |
| `pack_workspace` | Shares storage between temporaries whose lifetimes do not overlap |
| `name_products` | Names a product of two locals that several statements repeat, outside widened loops |
| `coalesce_stores` | Pairs stores to adjacent `float64` elements |
| `prepare_scalar` | Splits deeply nested scalar expressions into bounded statements |

The `reciprocal` and `lanes` options add two passes before `pack_workspace`.
`optimize_program` in the same file shows where. Each pass returns a new
program, and lowering verifies the result before rendering C.

## Work shared across stages

A stage often reads a parameter that is the same at every stage, such as a
weight matrix. The stage function cannot know that, so each call recomputes
everything derived from it:

```python
@sc.function(sc.arg("x", 3), sc.arg("w", 9), outputs=sc.arg("y"))
def stage(x: sc.Expr, w: sc.Expr):
    return (w.reshape((3, 3)).exp() @ x).sin()

@sc.function(sc.arg("xs", 15), sc.arg("w", 9), outputs=sc.arg("ys"))
def horizon(xs: sc.Expr, w: sc.Expr):
    return sc.vmap(stage, 5)(xs.reshape((5, 3)), sc.broadcast(w)).ravel()
```

`sc.broadcast(w)` passes the same nine values to all five calls. Lowered, the loop calls `@stage` five times, and `@stage` evaluates
`exp` on all nine entries of `w` each time. `hoist_invariant` splits the stage
in two. The part that reads only `w` becomes a procedure called once before
the loop, and its result is passed to the rest of the stage as an extra input
(listing after `hoist_invariant`, trimmed to the horizon procedure):

```
prog.proc @horizon(%xs: memref<15xfloat64>, %w_: memref<9xfloat64>, %ys: memref<15xfloat64>) {
  %t0 = prog.buffer : memref<15xfloat64, private>
  %it_t0_t0 = prog.buffer : memref<3x3xfloat64, private>
  prog.call @stage_hoist_1(%w_[0], %it_t0_t0) {n_in=1, n_out=1}
  prog.for %it_t0 = 0 to 5 step 1 {kind=global} {
    prog.call @stage_hoisted_1(%xs[prog.add(0, prog.mul(3, %it_t0))], %w_[0], %it_t0_t0, %t0[prog.mul(%it_t0, 3)]) {n_in=3, n_out=1}
  }
  prog.for %i_ys = 0 to 15 step 1 {kind=global} {
    prog.store prog.load %t0[%i_ys], %ys[%i_ys] : float64
  }
}
```

Loop-invariant code motion is a standard compiler optimization[^dragon]. What
is particular here is that the invariance is found across a call boundary: the
mapped call says which arguments are broadcast, and the pass rewrites the
callee accordingly. After the later passes, the exponentials run once before
the loop and each iteration does only the matrix-vector product and the sine.

## Mapped stages and their consumers

When the caller uses only part of a mapped result, `fuse_ranges` propagates
that use into the loop. Taking the first element of each stage output:

```python
@sc.function(sc.arg("x", 3), outputs=sc.arg("y"))
def stage(x):
    return x.sin() * x

@sc.function(sc.arg("xs", 15), outputs=sc.arg("firsts"))
def firsts(xs):
    return sc.vmap(stage, 5)(xs.reshape((5, 3))).ravel()[::3]
```

```
prog.module {
  prog.proc @firsts(%xs: memref<15xfloat64>, %firsts_2: memref<5xfloat64>) {
    prog.for %v0 = 0 to 5 step 1 {kind=global} {
      %v1 = prog.assign prog.load %xs[prog.mul(3, %v0)] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v1), %v1), %firsts_2[%v0] : float64
    }
  }
}
```

The 15-element intermediate result is gone, and so is the work for the two
outputs per stage that nothing reads. The loop writes straight into `firsts`.
The pass does this only for stages that `scalarize` has already expanded, and it
leaves a buffer in place wherever a dependency, an overlapping write or a
pointer escaping into a call makes the substitution unsafe.

## Sums of scattered pieces

The gradient of a function of overlapping slices adds one zero-padded
contribution per slice. Each contribution alone would be a full-size temporary
filled with zeros, and then the temporaries would be summed:

```python
@sc.function(sc.arg("x", 6), outputs=sc.arg("c"))
def cost(x):
    return (x[0:4].sin()).sum() + (x[2:6].cos()).sum()
```

Lowering instead zeroes the output once and has each contribution add into its
own window of it, so the two six-element temporaries never exist. This is the
program straight after lowering:

```
prog.module {
  prog.proc @cost_grad_c_x(%x: memref<6xfloat64>, %grad_c_x: memref<6xfloat64>) {
    prog.for %z_grad_c_x = 0 to 6 step 1 {kind=global} {
      prog.store 0, %grad_c_x[%z_grad_c_x] : float64
    }
    prog.for %i_grad_c_x = 0 to 4 step 1 {kind=global} {
      prog.store prog.neg(prog.sin(prog.load %x[prog.add(2, %i_grad_c_x)])), %grad_c_x[prog.add(2, %i_grad_c_x)] : float64
    }
    prog.for %i_grad_c_x_2 = 0 to 4 step 1 {kind=global} {
      prog.store prog.add(prog.load %grad_c_x[%i_grad_c_x_2], prog.cos(prog.load %x[%i_grad_c_x_2])), %grad_c_x[%i_grad_c_x_2] : float64
    }
  }
}
```

The slices of `x` are read in place. The terms are added in the order the
expression writes them: a scatter that repeats an index an earlier term also
writes keeps a buffer of its own.

## Repeated constant tables

A constant array that repeats one tile is stored as that tile and indexed
modulo its length:

```python
import numpy as np

@sc.function(sc.arg("x", 12), outputs=sc.arg("y"))
def scaled(x):
    return x * sc.const(np.tile([1.0, 2.0, 3.0], 4))
```

Before `fold_tiles`:

```
%k0 = prog.buffer : memref<12xfloat64, constant> = dense<[1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]>
prog.for %i_y = 0 to 12 step 1 {kind=global} {
  prog.store prog.mul(prog.load %x[%i_y], prog.load %k0[%i_y]), %y[%i_y] : float64
}
```

After:

```
%k0 = prog.buffer : memref<3xfloat64, constant> = dense<[1.0, 2.0, 3.0]>
prog.for %i_y = 0 to 12 step 1 {kind=global} {
  prog.store prog.mul(prog.load %x[%i_y], prog.load %k0[prog.mod(%i_y, 3)]), %y[%i_y] : float64
}
```

The pass compares values bit for bit, so `-0.0` and `0.0` or two NaN payloads
are different values. It leaves a table alone if it is aliased by a view,
passed to a call or written, since other code could then depend on its full
length.

## Vector lanes

With the `lanes` option, the passes group independent loop iterations so the C
compiler can map them onto vector instructions. The
[code generation guide](../guide/codegen.md#cpu-targets-vector-lanes-and-math-libraries)
covers the options. This is the C for the fused loop of the first section, with
ten elements and `render_c_source(f, lanes=4, dialect="c")`, trimmed to the
lane helper and its caller:

```c
static inline void lanes_1(long long i, long long n, double* out, const double* x, const double* y) {
  for (long long k = 0; k < n; ++k) {
    double v0 = y[((i + k) < 9 ? (i + k) : 9)];
    out[((i + k) < 9 ? (i + k) : 9)] = ((sin(x[((i + k) < 9 ? (i + k) : 9)]) + v0) * v0);
  }
}
static inline void SCALY_KERNEL_f(const double* x, const double* y, double* out) {
  for (long long i_out_start = 0; i_out_start <= 10 - SCALY_WIDTH_4_4_4_4; i_out_start += SCALY_WIDTH_4_4_4_4) {
    lanes_1(i_out_start, SCALY_WIDTH_4_4_4_4, out, x, y);
  }
#if (10 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_1(10 - 10 % SCALY_WIDTH_4_4_4_4, 10 % SCALY_WIDTH_4_4_4_4, out, x, y);
#endif
}
```

The full groups and the final partial group call the same helper with the
index of the group's first element and the number of valid lanes. Every lane's
index is clamped to the last element, 9, so no lane reads past the end of an
input. Only valid lanes are
stored. The arrays therefore need no padding, and their layout does not depend
on the width.

`SCALY_WIDTH_4_4_4_4` is a preprocessor macro, so the width is fixed when the
C is compiled. It is the requested width, capped for each loop by an estimate
of how many values the loop body keeps live against the number of vector
registers on the target, so a large body gets fewer lanes. It is also capped
at the smallest power of two not below the loop's iteration count. In the default
`gnu` dialect the helper uses a vector type, loading and storing whole groups
from the first element when all lanes are valid, and falling back to a per-lane
loop with the clamped indices for the partial group. A mapped loop is widened
after its stage has been inlined. If the stage reads a strided input repeatedly,
the compiler can copy it once per group so that neighbouring lanes read adjacent
values. The steps of a `scan` or `while_loop` are never widened, only the loops inside
one step. A loop stays scalar if it touches integer values, still contains a call,
or carries a dependency between iterations other than an ordered sum.

The seed axis of a forward matrix derivative can get lanes when its stores
are independent across seeds. For each output buffer, the stores must advance
by the same stride. The largest and smallest offsets, including those reached
by nested loops, must differ by less than that stride. A strided batch axis
gets lanes only when no loop inside it can be widened.

Lowering can emit a demanded interval of a dense tensor as boxes along its
axes. A matrix interval can have a partial first row, a group of complete rows,
and a partial last row. The loops use the box coordinates directly in their
offsets.

When a floating-point sum, maximum or minimum has bounds loaded from a table,
each lane combines every lane-count-th term into its own accumulator. A
remainder loop handles the terms left over, then the accumulators are combined.
A maximum or minimum propagates NaN from any lane or from the remainder. The
changed addition order can round differently from a sum without lanes.

## Temporary storage

`pack_workspace` lets temporaries share memory when their lifetimes do not
overlap. In this function, the product `A @ B` is dead once its sum is taken,
before `B @ A` is computed:

```python
@sc.function(sc.arg("A", (40, 40)), sc.arg("B", (40, 40)), outputs=sc.arg("out"))
def f(A: sc.Expr, B: sc.Expr):
    return (A @ B).sum() + (B @ A).sum()
```

| Temporary | Elements | Holds | Live from | Until | Slot |
| --- | --- | --- | --- | --- | --- |
| `t0` | 1600 | `A @ B` | first product | first sum | `s0` |
| `t1` | 1 | first sum | first sum | final addition | `s1` |
| `t2` | 1600 | `B @ A` | second product | second sum | `s0` |
| `t3` | 1 | second sum | second sum | final addition | `s2` |

The two products share slot `s0`. The two sums cannot share, because `t1` is
still live when `t3` is written. The pass walks the temporaries in the order
they are first written and gives each the first free slot of the same data type,
a greedy interval assignment like linear-scan register allocation[^linscan].
A view such as a slice keeps the buffer it points into live until the view's
last use.

Inside a widened mapped loop, a temporary of the mapped stage holds one value
per lane and lives within one group of iterations, so the temporaries of a
stage share slots as the stage's own kernels finish with them. A smaller one can
also use the unused end of a larger slot while the values held there end before
it.

With the default frame budget, these slots stay local arrays. With
`frame_budget=8192`, the largest slot moves to the caller's workspace.
Each dtype has its own array, and every spilled slot starts at a multiple
of 64 bytes within that array. For this example the header declares:

```c
typedef struct {
  SCALY_ALIGNAS(64) double f64[1600];
} f_workspace_t;
#define f_WORKSPACE_BYTES 12800
#define f_FRAME_BYTES 4112
```

The shared slot needs space for 1,600 doubles. The frame estimate counts
the two other slots and the fixed allowance for scalar spills. For each
dtype, a procedure adds its own spills to the largest requirement among its
callees. Calls reuse the part of each array after the caller's own spills.
See [Working memory](../guide/codegen.md#working-memory) for sizing and allocation.

## Arithmetic semantics

Scaly simplifies expressions as algebra over real numbers, not as IEEE 754
floating-point arithmetic[^goldberg]. The two disagree at invalid and
exceptional inputs:

```python
import numpy as np

@sc.function(sc.arg("x", 4), outputs=sc.arg("y"))
def f(x):
    return 0 / x + x / x

print(f(np.array([0.0, np.nan, np.inf, 2.0])))  # [1. 1. 1. 1.]
```

| `x` | `0.0` | `nan` | `inf` | `2.0` |
| --- | --- | --- | --- | --- |
| NumPy, `0 / x + x / x` | `nan` | `nan` | `nan` | `1.0` |
| Scaly | `1.0` | `1.0` | `1.0` | `1.0` |

`0 / x` became zero and `x / x` became one before any C existed. In general,
simplification can change how NaN and infinity propagate, the sign of zero,
overflow, underflow and intermediate rounding. Do not use an invalid operation
in a model to detect invalid input.

The same holds for constants. The identities apply to a constant operand like
any other, and they can apply before the constants are evaluated. So
`sc.const(np.inf) * 0` becomes `0`, because `x * 0 = 0` applies first, and it
never reaches the NaN that IEEE 754 gives. This is intended: simplification
treats every operand as a real number. To put a NaN in a model, write
`sc.const(np.nan)`, which is kept as is.

Scalar expansion keeps the order in which a reduction adds its terms, and so
does lane widening, except for the [partial sums](#vector-lanes) of a sum whose
bounds are loaded from a table. Scalar and loop forms of the same function are still not promised to
give bit-identical results, because the expression trees differ and the C
compiler rounds each one its own way. They can also differ at invalid operations
because [expansion skips known-zero entries](#loops-or-scalar-code). Neither the
JIT nor the recipe for exported code enables `-ffast-math`. Both pass `-fno-math-errno`, and the
lowering hints do not change these flags.

The sign of a zero result is not specified either. The sum of `[-0.0, -0.0]` is `-0.0` under
`.with_lowering("scalar")`, which adds the terms without the zero a sum starts from, and `0.0`
under `"block"` and in NumPy. Scaly does not spend an addition in every scalar-lowered sum to
make them agree.

`reciprocal=True` allows one further change. A division `x / y` whose divisor
does not change inside a loop becomes a multiplication by `1 / y` computed
before the loop. For `x / s`, with `x` of four elements and `s` a scalar input,
the `reciprocal=True` render option gives, trimmed to the procedure body:

```
%inv = prog.assign prog.div(1, prog.load %s[0]) : float64 {declare=True}
prog.for %i_y = 0 to 4 step 1 {kind=global} {
  prog.store prog.mul(prog.load %x[%i_y], %inv), %y[%i_y] : float64
}
```

This changes rounding and can overflow where the division does not:
`1e-310 / 1e-310` is `1.0`, but `1 / 1e-310` is already `inf`. Vector math
libraries can also round differently from scalar math calls. Neither option
enables any other fast-math behaviour.

[^pe]: Neil D. Jones, Carsten K. Gomard and Peter Sestoft, *Partial Evaluation
    and Automatic Program Generation*, Prentice Hall, 1993.
    [Online edition](https://raspi.itu.dk/people/sestoft/pebook/).
[^dragon]: Alfred V. Aho, Monica S. Lam, Ravi Sethi and Jeffrey D. Ullman,
    *Compilers: Principles, Techniques, and Tools*, 2nd edition,
    Addison-Wesley, 2006, chapter 9.
[^halide]: Jonathan Ragan-Kelley et al., "Halide: a language and compiler for
    optimizing parallelism, locality, and recomputation in image processing
    pipelines", PLDI 2013.
    [doi:10.1145/2491956.2462176](https://doi.org/10.1145/2491956.2462176).
[^linscan]: Massimiliano Poletto and Vivek Sarkar, "Linear scan register
    allocation", ACM Transactions on Programming Languages and Systems 21(5),
    1999. [doi:10.1145/330249.330250](https://doi.org/10.1145/330249.330250).
[^goldberg]: David Goldberg, "What every computer scientist should know about
    floating-point arithmetic", ACM Computing Surveys 23(1), 1991.
    [doi:10.1145/103162.103163](https://doi.org/10.1145/103162.103163).
