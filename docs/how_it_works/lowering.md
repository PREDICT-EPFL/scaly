# Lowering and optimization

Lowering turns a function's expressions into range stores and the stores into a
program, through the three dialects of the
[architecture overview](architecture.md#why-three-dialects). Most decisions are
taken on the range dialect, where a loop is still a value that can be moved,
merged or written out. This page follows functions through each step. Every
listing is real output. The listings trim the attributes of `prog.module` and
`prog.proc` lines, and trim more where they say so.

## The pipeline

`lower_function` in `src/scaly/passes/range/__init__.py` runs these steps on a
function and on the functions it calls:

| Step | What it does |
| --- | --- |
| Normalization | Simplifies the expressions and merges repeated ones |
| `rangeify` | Turns the expressions into range stores, and decides which values are stored and at which entries |
| `inline_stores` | Puts a stored value back into its readers when recomputing it costs less than storing and reloading it |
| `scalarize` | Writes out small ranges and short fixed-length loops as scalar stores |
| `schedule` | Chooses the ranges to vectorize and arranges the others for the C compiler |
| `bufferize` | Turns each store into a loop nest of the program dialect |
| [C preparation](#c-preparation) | Program passes that pack temporaries and shape statements for C |

Lowering verifies the range graph after each of the four range passes, and the
program before and after C preparation. To watch a function go through the
range passes, give `lower_function` an `observe_range` callback, as the example
of [the range dialect](ir.md#the-range-dialect) does.

## From expressions to stores

`rangeify` walks back from the outputs. Each output asks for its expression at
one range per axis, and each operation asks its operands for the entries it
reads. A value that every reader asks for at the same place is computed inside
that reader, and nothing is stored for it. A transpose, a reshape, a slice or a
gather is never stored either. It only changes the place its reader asks the
source for. For this function

```python
from typing import Annotated

import scaly as sc

@sc.function
def f(x: Annotated[sc.VectorXd, 8], y: Annotated[sc.VectorXd, 8]) -> Annotated[sc.DenseTensor, "out"]:
    return (x.sin() + y) * y
```

the whole function is one store over one range:

```
range.func(%x: param<8xfloat64, input>, %y: param<8xfloat64, input>, %out: param<8xfloat64, output>) {
  %r0 = range.range dense<8> {axis=loop} : int64
  %0 = range.index %y[%r0] : float64
  %1 = range.store %out[%r0] = range.mul(range.add(range.sin(range.index %x[%r0]), %0), %0) over (%r0) : float64
}
```

None of the later range passes changes it, and `bufferize` turns it into one
loop:

```
prog.module {
  prog.proc @f(%x: memref<8xfloat64>, %y: memref<8xfloat64>, %out: memref<8xfloat64>) {
    prog.for %i = 0 to 8 step 1 {kind=global} {
      %v0 = prog.assign prog.load %y[%i] : float64 {declare=True}
      prog.store prog.mul(prog.add(prog.sin(prog.load %x[%i]), %v0), %v0), %out[%i] : float64
    }
  }
}
```

The last operation writes straight into the output buffer. The read of `y` is
used twice, so it has a name in both listings.

A value gets a buffer of its own in three cases. A call or a carried loop reads
it, since a procedure reads its arguments from memory. Two readers ask for
it at different places. Or a reader asks for it again and again under a range
its own place does not depend on. Storing it then trades memory traffic for
recomputation[^halide]. Broadcasting is the common case of the third. Here
three sines feed twelve products:

```python
@sc.function
def f(x: sc.Vector3d, y: Annotated[sc.MatrixXd, (4, 3)]) -> Annotated[sc.DenseTensor, "out"]:
    return x.sin() * y
```

```
prog.module {
  prog.proc @f(%x: memref<3xfloat64>, %y: memref<4x3xfloat64>, %out: memref<4x3xfloat64>) {
    %s0 = prog.buffer : memref<3xfloat64, private>
    prog.for %i = 0 to 3 step 1 {kind=global} {
      prog.store prog.sin(prog.load %x[%i]), %s0[%i] : float64
    }
    prog.for %i_2 = 0 to 4 step 1 {kind=global} {
      %v = prog.assign prog.mul(%i_2, 3) : int64 {declare=True}
      prog.for %i_3 = 0 to 3 step 1 {kind=global} {
        %v0 = prog.assign prog.add(%v, %i_3) : int64 {declare=True}
        prog.store prog.mul(prog.load %s0[%i_3], prog.load %y[%v0]), %out[%v0] : float64
      }
    }
  }
}
```

Evaluating the sine in the product's loops would call `sin` twelve times instead
of three, so it is stored. One cheap operation on inputs or constants, such as
an addition, is recomputed instead, because a load costs about as much.

`inline_stores` then looks at each stored value again with its readers known. A
value that is a few arithmetic operations, read a few times, goes back into its
readers and loses its buffer. A value that holds a sum, a call, or a library
function such as `sin`, `exp` or `pow` always stays stored, so that work is
never repeated.

A called function becomes its own procedure and a `prog.call`. `sc.vmap` becomes
a loop with the function's body inside it, and `sc.scan` a loop that carries
its state from one iteration to the next.
[Calls and loops after lowering](ir.md#calls-and-loops-after-lowering) shows a
call and a mapped loop.

A case that lowering does not support raises a `NotImplementedError`. A solver
call is not lowered at all. Its plugin renders the wrapper, and only the oracles
it calls go through this page's pipeline.

## Entries no reader uses

Because every value is asked for at the entries its readers use, the entries
nobody reads are never computed. A sparse derivative's recovery is the common
case, where a gather picks the nonzeros of a dense product and leaves the rest.
Here a gather keeps one column of a product:

```python
@sc.function
def column(
    a: Annotated[sc.MatrixXd, (4, 3)],
    b: Annotated[sc.MatrixXd, (3, 5)],
) -> Annotated[sc.DenseTensor, "out"]:
    return sc.gather(a @ b, [2, 7, 12, 17])
```

After `rangeify`:

```
range.func(%a: param<12xfloat64, input>, %b: param<15xfloat64, input>, %out: param<4xfloat64, output>) {
  %r0 = range.range dense<4> {axis=loop} : int64
  %r1 = range.range dense<3> {axis=reduce} : int64
  %0 = range.reduce add(0.0, range.mul(range.index %a[range.add(range.mul(%r0, 3), %r1)], range.index %b[range.add(range.mul(%r1, 5), 2)])) over (%r1) : float64
  %1 = range.store %out[%r0] = %0 over (%r0) : float64
}
```

The gather asks the product for four entries, and the product asks `a` for its
four rows and `b` for one column. No value of the product's shape exists. The
four dot products go straight into `out`, with 12 multiplications instead of
60. The same question runs back through transposes, slices, sums,
concatenations and scatters, so a gather at the end of a chain reaches back to
the values it needs.

The final program has one more loop:

```
prog.module {
  prog.proc @column(%a: memref<4x3xfloat64>, %b: memref<3x5xfloat64>, %out: memref<4xfloat64>) {
    %s0 = prog.buffer : memref<3xfloat64, private>
    prog.for %i = 0 to 3 step 1 {kind=global} {
      prog.store prog.load %b[prog.add(prog.mul(%i, 5), 2)], %s0[%i] : float64
    }
    prog.for %i_2 = 0 to 4 step 1 {kind=global} {
      %acc = prog.assign 0 : float64 {declare=True}
      %v = prog.assign prog.mul(%i_2, 3) : int64 {declare=True}
      prog.for %r = 0 to 3 step 1 {kind=reduce} {
        %acc = prog.assign prog.add(%acc, prog.mul(prog.load %a[prog.add(%v, %r)], prog.load %s0[%r])) : float64
      }
      prog.store %acc, %out[%i_2] : float64
    }
  }
}
```

`schedule` added the first loop. The four sums all read the same column of `b`
at a stride of five, so it copies the column into three adjacent elements once.
When the sums run without vector lanes, the copy is limited to 4096 elements, a
field of `ScheduleTarget`. A larger operand is read where it lies, so that a
large weight matrix is not copied into the caller's workspace.

When a value read in part must still be stored, its buffer holds only what is
asked for. An elementwise value with several axes is stored over the smallest
box that holds the entries asked for, so its loops stay contiguous. Any other
value is stored at exactly those entries, through a constant index table when
arithmetic on the loop counter cannot reach them.

A gather that reads a sum of scatters into zeros, as a sparse Hessian's
assembly does, takes each scattered value straight from where it is computed.
No buffer of the sum's size is formed, and the values that land on no read
entry are not computed.

A known zero in a dense value is not skipped in a loop, so
`x * sc.const([1.0, 0.0])` still multiplies both entries when both are read.

## Loops or scalar code

A small stage function is usually faster as straight-line scalar code than as a
set of three-iteration loops. `scalarize` writes such a range out. It replaces
the store over the range by one store per entry, each with constant indices.
With the default `auto` policy, a small stage mapped over a horizon keeps the
horizon loop and loses its own:

```python
@sc.function
def stage(x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return x.sin() * x

@sc.function
def horizon(xs: Annotated[sc.VectorXd, 15]) -> Annotated[sc.DenseTensor, "ys"]:
    return sc.vmap(stage, 5)(xs.reshape((5, 3))).ravel()
```

```
prog.module {
  prog.proc @horizon(%xs: memref<15xfloat64>, %ys: memref<15xfloat64>) {
    prog.for %it = 0 to 5 step 1 {kind=serial} {
      %v0 = prog.assign prog.mul(%it, 3) : int64 {declare=True}
      %v1 = prog.assign prog.load %xs[%v0] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v1), %v1), %ys[%v0] : float64
      %v2 = prog.assign prog.add(%v0, 1) : int64 {declare=True}
      %v3 = prog.assign prog.load %xs[%v2] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v3), %v3), %ys[%v2] : float64
      %v4 = prog.assign prog.add(%v0, 2) : int64 {declare=True}
      %v5 = prog.assign prog.load %xs[%v4] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v5), %v5), %ys[%v4] : float64
    }
  }
}
```

The horizon loop survives, and the stage body inside it is three scalar
stores. Ending the stage with `return (x.sin() * x).block()` keeps the
stage's own loop inside the horizon loop:

```
prog.module {
  prog.proc @horizon(%xs: memref<15xfloat64>, %ys: memref<15xfloat64>) {
    prog.for %it = 0 to 5 step 1 {kind=serial} {
      prog.for %i = 0 to 3 step 1 {kind=global} {
        %v0 = prog.assign prog.add(prog.mul(%it, 3), %i) : int64 {declare=True}
        %v1 = prog.assign prog.load %xs[%v0] : float64 {declare=True}
        prog.store prog.mul(prog.sin(%v1), %v1), %ys[%v0] : float64
      }
    }
  }
}
```

In both forms the stage reads `xs` and writes `ys` in place. A mapped function
is lowered inside its loop, so no call and no copy of its result stand between a
stage and the code around it.

Writing a range out runs it at compile time with symbolic values, folding
arithmetic as it goes, so a multiplication by a known zero disappears instead
of becoming a statement. This is partial evaluation[^pe] with every loop bound
known.

Scalarization also tracks entries known to be zero, including those with a
constant zero factor or a quotient whose numerator is zero. It writes zero to
those entries, including temporaries, without evaluating their arithmetic.
Under `.scalar()`, `sc.const([0, 1]) / sc.const([0, 0])` therefore gives
`[0, inf]`, while the loop form computes `0 / 0` and gives `[nan, inf]`. Under
`auto`, this behaviour depends on where the expression sits and whether its
function fits the size limits below.

The choice is driven by `Expr.lowering`, a field every expression node carries.
It is `"auto"` unless you set it with `.scalar()` or `.block()`, and it
propagates to the nodes built from the hinted one. The hints of a function's
nodes combine into the policy for that function:

| Hint | Effect on the function that holds it |
| --- | --- |
| none | `auto`: write out small ranges, except the entry point's own |
| `.scalar()` | Write out every range, ignoring the size limits, including in the entry point |
| `.block()` | Keep loops and buffers |

A `block` hint anywhere in a function wins over `.scalar()`. Under `auto`, the
size limits are fields of `ScheduleTarget` in `passes/range/schedule.py`: 4096
scalar operations for the ranges one function writes out, and 256 for a
fixed-length `sc.scan`, which is unrolled below that limit even in the entry
point. A solver call also keeps its caller in loop form. A derivative built
from a hinted function inherits the hint, so a scalar stage model gets scalar
derivative procedures too.

Calls follow the same policy. A small function that neither prints nor calls
external C is written out into its caller in place of the call, except in the
entry point, which keeps its calls.

A hint only chooses between loops and scalar code. Every other step still runs
on a `.block()` function.

The copies around the entry point's calls are the exception to keeping those
calls as written. A procedure reads each argument as adjacent elements in
row-major order. A contiguous slice or a reshape of a buffer already is that,
so the call takes a pointer into the caller's buffer and nothing is copied. A
slice of `xs` that starts at element 30 is passed as `xs + 30` in C. The caller
still copies an argument into a temporary before the call when it writes that
buffer again before the last call that reads the argument, or when the
argument's elements are not adjacent in that order, as in a strided or
transposed slice or a sparse value declared in another layout. A result that
lands on such elements is copied out the same way. When the callee is scalar
code, its loads and stores have constant indices. `fold_reorders` then gives a
copy of the callee the caller's indices instead, and the copy loop, its index
table and its temporary disappear. A scalar callee reads a contiguous slice
this way too, in place of taking a pointer. The procedure
`@terminal_reordered` in
[Calls and loops after lowering](ir.md#calls-and-loops-after-lowering) is such
a copy. A temporary that two calls read stays.

## Work shared across stages

A stage often reads a parameter that is the same at every stage, such as a
weight matrix. The stage function cannot know that, so on its own it would
recompute everything derived from the parameter at each stage:

```python
@sc.function
def stage(x: sc.Vector3d, weights: Annotated[sc.VectorXd, 9]) -> Annotated[sc.DenseTensor, "y"]:
    return (weights.reshape((3, 3)).exp() @ x).sin()

@sc.function
def horizon(
    xs: Annotated[sc.VectorXd, 15],
    weights: Annotated[sc.VectorXd, 9],
) -> Annotated[sc.DenseTensor, "ys"]:
    return sc.vmap(stage, 5)(xs.reshape((5, 3)), sc.broadcast(weights)).ravel()
```

`sc.broadcast(weights)` passes the same nine values to all five stages.
`rangeify` puts the part of the stage that reads only broadcast arguments in
front of the loop, where it runs once:

```
prog.module {
  prog.proc @horizon(%xs: memref<15xfloat64>, %weights: memref<9xfloat64>, %ys: memref<15xfloat64>) {
    %s0 = prog.buffer : memref<9xfloat64, private>
    prog.store_pair prog.exp(prog.load %weights[0]), prog.exp(prog.load %weights[1]), %s0[0] : float64
    prog.store_pair prog.exp(prog.load %weights[2]), prog.exp(prog.load %weights[3]), %s0[2] : float64
    prog.store_pair prog.exp(prog.load %weights[4]), prog.exp(prog.load %weights[5]), %s0[4] : float64
    prog.store_pair prog.exp(prog.load %weights[6]), prog.exp(prog.load %weights[7]), %s0[6] : float64
    prog.store prog.exp(prog.load %weights[8]), %s0[8] : float64
    prog.for %it = 0 to 5 step 1 {kind=serial} {
      %v0 = prog.assign prog.mul(%it, 3) : int64 {declare=True}
      %v1 = prog.assign prog.load %xs[%v0] : float64 {declare=True}
      %v2 = prog.assign prog.add(%v0, 1) : int64 {declare=True}
      %v3 = prog.assign prog.load %xs[%v2] : float64 {declare=True}
      %v4 = prog.assign prog.add(%v0, 2) : int64 {declare=True}
      %v5 = prog.assign prog.load %xs[%v4] : float64 {declare=True}
      prog.store prog.sin(prog.add(prog.add(prog.mul(prog.load %s0[0], %v1), prog.mul(prog.load %s0[1], %v3)), prog.mul(prog.load %s0[2], %v5))), %ys[%v0] : float64
      prog.store prog.sin(prog.add(prog.add(prog.mul(prog.load %s0[3], %v1), prog.mul(prog.load %s0[4], %v3)), prog.mul(prog.load %s0[5], %v5))), %ys[%v2] : float64
      prog.store prog.sin(prog.add(prog.add(prog.mul(prog.load %s0[6], %v1), prog.mul(prog.load %s0[7], %v3)), prog.mul(prog.load %s0[8], %v5))), %ys[%v4] : float64
    }
  }
}
```

The nine exponentials run once, into `%s0`, and each iteration does only the
matrix-vector product and the sine. Loop-invariant code motion is a standard
compiler optimization[^dragon]. What is particular here is where the invariance
comes from. The mapped call says which arguments are broadcast, so nothing has
to be proved about the loop.

## Mapped stages and their consumers

When the caller uses only part of a mapped result, only that part is asked of
the stage. Taking the first element of each stage output:

```python
@sc.function
def stage(x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return x.sin() * x

@sc.function
def firsts(xs: Annotated[sc.VectorXd, 15]) -> Annotated[sc.DenseTensor, "first"]:
    return sc.vmap(stage, 5)(xs.reshape((5, 3))).ravel()[::3]
```

```
prog.module {
  prog.proc @firsts(%xs: memref<15xfloat64>, %first: memref<5xfloat64>) {
    prog.for %it = 0 to 5 step 1 {kind=serial} {
      %v0 = prog.assign prog.load %xs[prog.mul(%it, 3)] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v0), %v0), %first[%it] : float64
    }
  }
}
```

The 15-element intermediate result is gone, and so is the work for the two
outputs per stage that nothing reads. The loop writes straight into `first`,
and the procedure declares no buffer of its own.

## Sums of scattered pieces

The gradient of a function of overlapping slices adds one zero-padded
contribution per slice. Each contribution alone would be a full-size temporary
filled with zeros, and then the temporaries would be summed:

```python
@sc.function
def cost(x: Annotated[sc.VectorXd, 6]) -> Annotated[sc.DenseTensor, "c"]:
    return (x[0:4].sin()).sum() + (x[2:6].cos()).sum()
```

`rangeify` instead asks each contribution only for the entries where it lands,
and splits the output's store where the set of contributions changes.
`sc.gradient(cost)` lowers to:

```
prog.module {
  prog.proc @cost_grad_c_x(%x: memref<6xfloat64>, %grad_c_x: memref<6xfloat64>) {
    %s0 = prog.buffer : memref<4xfloat64, private>
    prog.for %i = 0 to 4 step 1 {kind=global} {
      prog.store prog.cos(prog.load %x[%i]), %s0[%i] : float64
    }
    prog.for %i_2 = 0 to 2 step 1 {kind=global} {
      prog.store prog.add(0, prog.load %s0[%i_2]), %grad_c_x[%i_2] : float64
    }
    %s1 = prog.buffer : memref<4xfloat64, private>
    prog.for %i_3 = 0 to 4 step 1 {kind=global} {
      prog.store prog.neg(prog.sin(prog.load %x[prog.add(%i_3, 2)])), %s1[%i_3] : float64
    }
    prog.for %i_4 = 0 to 2 step 1 {kind=global} {
      prog.store prog.add(0, prog.load %s1[prog.add(%i_4, 2)]), %grad_c_x[prog.add(%i_4, 4)] : float64
    }
    prog.for %i_5 = 0 to 2 step 1 {kind=global} {
      %v0 = prog.assign prog.add(%i_5, 2) : int64 {declare=True}
      prog.store prog.add(prog.add(0, prog.load %s1[%i_5]), prog.load %s0[%v0]), %grad_c_x[%v0] : float64
    }
  }
}
```

The slices of `x` are read in place. Each derivative is stored once, in `%s0`
and `%s1`, because two pieces of the output read it. Elements 0 and 1 of the
gradient take the cosine alone, elements 4 and 5 the negated sine alone, and
elements 2 and 3 their sum. The output is never zeroed, and the two six-element
temporaries never exist.

## Repeated constant tables

A constant array that repeats one tile is stored as that tile and read modulo
its length:

```python
import numpy as np

@sc.function
def scaled(x: Annotated[sc.VectorXd, 12]) -> Annotated[sc.DenseTensor, "y"]:
    return x * sc.const(np.tile([1.0, 2.0, 3.0], 4))
```

After `rangeify`:

```
range.func(%x: param<12xfloat64, input>, %y: param<12xfloat64, output>) {
  %r0 = range.range dense<12> {axis=loop} : int64
  %k0 = range.const dense<[1., 2., 3.]> : float64
  %0 = range.store %y[%r0] = range.mul(range.index %x[%r0], range.index %k0[range.mod(%r0, 3)]) over (%r0) : float64
}
```

A remainder at every iteration is slow and stops the C compiler from
vectorizing the loop. `schedule` therefore splits the range in two, one over
the repeats and one over the tile, and the remainder disappears:

```
prog.module {
  prog.proc @scaled(%x: memref<12xfloat64>, %y: memref<12xfloat64>) {
    %k = prog.buffer : memref<3xfloat64, constant> = dense<[1.0, 2.0, 3.0]>
    prog.for %i = 0 to 4 step 1 {kind=global} {
      %v = prog.assign prog.mul(%i, 3) : int64 {declare=True}
      prog.for %i_2 = 0 to 3 step 1 {kind=global} {
        %v0 = prog.assign prog.add(%v, %i_2) : int64 {declare=True}
        prog.store prog.mul(prog.load %x[%v0], prog.load %k[%i_2]), %y[%v0] : float64
      }
    }
  }
}
```

Values are compared bit for bit, so `-0.0` and `0.0` are different values and a
table that mixes them in one position of the tile is not a repeat.

## Vectorization

With `vector_width` set to 2, 4, 8 or `"auto"`, `schedule` marks one range of
each store that qualifies as a `vector` range, and `bufferize` gives it a loop
that takes a group of iterations at a time. The C compiler maps a group onto
vector instructions. The
[code generation guide](../guide/codegen.md#cpu-targets-vector-width-and-math-libraries)
covers the options. For the fused function of the first section with ten
elements and `vector_width=4`, the range after `schedule` reads

```
%r0 = range.range dense<10> {axis=vector, vector_width=4} : int64
```

and `render_c_source(f, vector_width=4, dialect="c")` gives, trimmed to the
group helper and its caller:

```c
static inline void lanes_1(long long i, long long n, double* out, const double* x, const double* y) {
  for (long long k = 0; k < n; ++k) {
    double v0 = y[((i + k) < 9 ? (i + k) : 9)];
    int64_t v1 = ((i + k) < 9 ? (i + k) : 9);
    out[v1] = ((sin(x[v1]) + v0) * v0);
  }
}
static inline void SCALY_KERNEL_f(const double* x, const double* y, double* out) {
  for (long long i_start = 0; i_start <= 10 - SCALY_WIDTH_4_4_4_4; i_start += SCALY_WIDTH_4_4_4_4) {
    lanes_1(i_start, SCALY_WIDTH_4_4_4_4, out, x, y);
  }
#if (10 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_1(10 - 10 % SCALY_WIDTH_4_4_4_4, 10 % SCALY_WIDTH_4_4_4_4, out, x, y);
#endif
}
```

A lane is one position within a group. The full groups and the final partial
group call the same helper with the index of the group's first element and the
number of valid lanes. Every lane's index is clamped to the last element, 9, so
no lane reads past the end of an input. Only valid lanes are stored. The arrays
therefore need no padding, and their layout does not depend on the width.

`SCALY_WIDTH_4_4_4_4` is a preprocessor macro, so the width is fixed when the
C is compiled. It is the requested width, capped for each loop by an estimate
of how many values the loop body keeps live against the number of vector
registers on the target, so a large body gets a smaller width. It is also
capped at the smallest power of two not below the loop's iteration count. In
the default `gnu` dialect the helper uses a vector type. It loads and stores
whole groups from the first element when all lanes are valid, and falls back
to a per-lane loop with the clamped indices for the partial group.

A range qualifies when it has at least as many iterations as the width, when
each iteration writes an element no other iteration touches, and when the
store's values all have one floating-point type. A mapped loop is vectorized as
a whole, with its stage inside. A store stays scalar if it converts between
floating-point types, takes a maximum or a minimum over a range, or still
holds a call.

A long sum is vectorized too. It keeps one partial sum per lane and adds the
partial sums at the end, so it adds its terms in another order than the
`vector_width=1` loop does.

## C preparation

`bufferize` leaves a complete program. The passes that follow do not change
what it computes. They run in the order of `PASS_PIPELINE` in
`src/scaly/passes/program/__init__.py`, after `fold_reorders`:

| Pass | What it does |
| --- | --- |
| `fold_reorders` | Folds the copies around the entry point's calls into [copies of the callees](#loops-or-scalar-code) |
| `prune_procedures` | Removes procedures that nothing calls any more |
| `merge_procedures` | Keeps one definition of procedures that are equal up to their local names, such as the procedures of two argument supports or two copies of one branch, and sends every call to it |
| `pack_masks` | Stores the constant tables of zeros and ones that assemble a compressed Hessian as bits, and splits their loop so that it vectorizes |
| `hoist_reciprocals` | With `reciprocal=True`, turns a division by a value that a loop does not change into a multiplication |
| `pack_workspace` | Shares storage between temporaries whose lifetimes do not overlap |
| `coalesce_stores` | Pairs stores to adjacent `float64` elements, the `prog.store_pair` lines above |
| `prepare_scalar` | Bounds scalar expression depth in statements that still need scalar scheduling |
| `narrow_tables` | Stores each constant index table as `uint8_t` or `int32_t` when its entries fit, and converts every entry it reads back to `int64_t` |

Each pass returns a new program, and lowering verifies the result before
rendering C.

## Temporary storage

`pack_workspace` lets temporaries share memory when their lifetimes do not
overlap. In this function each of `P` and `Q` is read at two places by its own
sum, so both are stored, and `P` is dead before `Q` is computed:

```python
@sc.function
def f(A: Annotated[sc.MatrixXd, (40, 40)], B: Annotated[sc.MatrixXd, (40, 40)]) -> sc.Tup[
    Annotated[sc.DenseTensor, "p"],
    Annotated[sc.DenseTensor, "q"],
]:
    P = (A * B).tanh()
    Q = (A + B).tanh()
    return sc.tup((P * P.T).sum(), (Q * Q.T).sum())
```

| Temporary | Elements | Holds | Live from | Until | Slot |
| --- | --- | --- | --- | --- | --- |
| `t` | 1600 | `P` | first loop | first sum | `s0` |
| `t_2` | 1600 | `Q` | third loop | second sum | `s0` |

The two share slot `s0`. The pass walks the temporaries in the order they are
first written and gives each the first free slot of the same data type, a
greedy interval assignment like linear-scan register allocation[^linscan].

With the default frame budget, the slot stays a local array. With
`frame_budget=8192`, it moves to the caller's workspace. Each dtype has its own
array, and every spilled slot starts at a multiple of 64 bytes within that
array. For this example the header declares:

```c
typedef struct {
  SCALY_ALIGNAS(64) double f64[1600];
} f_workspace_t;
#define f_WORKSPACE_BYTES 12800
#define f_FRAME_BYTES 4096
```

The shared slot needs space for 1,600 doubles. With it in the workspace, the
frame estimate is the fixed allowance for scalar spills alone. For each dtype,
a procedure adds its own spills to the largest requirement among its callees.
Calls reuse the part of each array after the caller's own spills. See
[Working memory](../guide/codegen.md#working-memory) for sizing and allocation.

## Arithmetic semantics

Scaly simplifies expressions as algebra over real numbers, not as IEEE 754
floating-point arithmetic[^goldberg]. The two disagree at invalid and
exceptional inputs:

```python
import numpy as np

@sc.function
def f(x: sc.Vector4d) -> Annotated[sc.DenseTensor, "y"]:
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

The scalar, loop and vectorized forms of the same function are not promised to
give bit-identical results. Their expression trees differ, and the C compiler
rounds each one its own way. A [vectorized sum](#vectorization) also adds its
terms in another order. The forms can differ at invalid operations too, because
[scalarization skips known-zero entries](#loops-or-scalar-code). Neither the
JIT nor the recipe for exported code enables `-ffast-math`. Both pass
`-fno-math-errno`, and the lowering hints do not change these flags.

The sign of a zero result is not specified either. The sum of `[-0.0, -0.0]` is
`-0.0` under `.scalar()`, which adds the terms without the zero a sum starts
from, and `0.0` under `.block()` and in NumPy. Scaly does not spend an addition
in every scalar sum to make them agree.

`reciprocal=True` allows one further change. A division `x / y` whose divisor
does not change inside a loop becomes a multiplication by `1 / y` computed
before the loop. For `x / s`, with `x` of four elements and `s` a scalar input,
the `reciprocal=True` render option gives, trimmed to the procedure body:

```
%v = prog.assign prog.load %s[0] : float64 {declare=True}
%inv = prog.assign prog.div(1, %v) : float64 {declare=True}
prog.for %i = 0 to 4 step 1 {kind=global} {
  prog.store prog.mul(prog.load %x[%i], %inv), %y[%i] : float64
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
