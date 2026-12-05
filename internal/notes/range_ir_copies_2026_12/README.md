# Sparse solver copies under Range IR

Profiled on la015 with GCC 13.3.0, the native Scaly recipe at four lanes, Valgrind 3.22.0, and the PIQP 0.7.0 plugin's `sparse_ldlt_cond` solver. Callgrind counts one solve after setup for each build. The generated code uses the benchmark's optimization flags plus debug information.

## Results

| Problem | Lowering | Instructions per solve | Memory routine instructions | Iterations |
| --- | --- | ---: | ---: | ---: |
| YAO | Range IR before | 6,480,516,121 | 3,800,841,875 | 57 |
| YAO | Range IR with the fill proof | 369,826,688 | 3,284,756 | 57 |
| YAO | Range IR | 374,257,128 | 9,772,620 | 57 |
| YAO | Default | 397,636,761 | 49,631,175 | 57 |
| YAO | PIQP | 170,449,674 | 3,747,717 | 57 |
| CVXQP1_M | Range IR before | 953,226,162 | 100,015,111 | 12 |
| CVXQP1_M | Range IR with the earlier fill proof | 727,122,427 | 7,422,573 | 12 |
| CVXQP1_M | Range IR with the batched fill proof | 719,874,121 | 164,283 | 12 |
| CVXQP1_M | Range IR | 726,920,427 | 7,434,828 | 12 |
| CVXQP1_M | Default | 810,272,012 | 59,719,387 | 12 |
| CVXQP1_M | PIQP | 791,794,011 | 569,686 | 12 |

On YAO, the factorization writes the carry in place, and the disabled refinement branches are empty.
The factorization still permutes the strict triangular entries when the factor leaves column-order storage.

The current Range IR compiler initializes the carry before the factorization. Compared with the
earlier CVXQP1_M build, it restores the 1,000-entry work-column fill, which takes 104,247 instructions.
The new build uses 91,966 fewer instructions in `memcpy`, and the memory-routine total rises by 12,255.

| CVXQP1_M build stage | Earlier fill proof (s) | Batched fill proof (s) | Current (s) |
| --- | ---: | ---: | ---: |
| Generate setup C | 1.163 | 3.449 | 2.172 |
| Generate solve C | 391.667 | 798.115 | 722.208 |
| Compile setup C | 0.314 | 0.566 | 0.364 |
| Compile solve C | 8.533 | 11.638 | 8.079 |

Other jobs kept la015 busy during the builds and profiles. The two current builds generated
byte-identical CVXQP1_M C in 722 and 986 seconds. The study reports instruction counts for the solve.

## What the memory-routine count leaves out

The count covers only calls to `memcpy`, `memmove` and `memset`. Indexed copy loops are not in it.

- **CVXQP1_M.** The two sparse triangular solves gather the strict factor from column order into their own order on every call. The factorization permutes the factor again on exit. With the fill proof, the profiler attributed 6.88 million, 5.16 million and 3.58 million instructions to those indexed stores. The copies follow the factor layouts in `src/scaly/linalg/sparse.py`.
- **YAO.** In the profile with the fill proof, 1.87 million memory-routine instructions came from the four-lane vector store helper in the generated C. The compiler turns the vector stores into `memcpy` calls, and the source audit counts them at the helper's line.

## Reproduce

From the repository root, prepare the gitignored build directory and extract the Valgrind package there.

```sh
study=internal/notes/range_ir_copies_2026_12
mkdir -p "$study/build"
(cd "$study/build" && apt-get download valgrind && dpkg-deb -x valgrind_*.deb valgrind)
```

Run the following for each of YAO and CVXQP1_M. Use `--lowering default` to build and profile
the default compiler. The profiles under `results/final` were collected with the fill proof.

```sh
uv run "$study/measure.py" build part-f YAO
uv run "$study/measure.py" profile part-f YAO
uv run "$study/measure.py" profile piqp YAO --lowering piqp
uv run "$study/audit.py" "$study/build/part-f/YAO"
```

Use `time` in place of `profile` for native timings. The driver times the generated C directly. PIQP reports its native solve time. The profile counts exclude both setups and include instructions in library routines reached from the solve, including compiler-generated calls to `memcpy` and `memset`.

The raw profiles and profiler logs under `results/` use lossless gzip compression.

## Starting copies

The source-site audits list direct and vectorized copy and fill loops under each generated procedure. They include a loop's source bound, the load or store, and the instructions Callgrind attributed to the store or call. Debug information can assign a loop's instructions to its header or a helper, so counts at individual source sites do not sum to the reported solve total.

| Procedure | Copies and fills |
| --- | --- |
| Sparse LDL factorization | The first two nested carry links copied the work column into and out of a separate slot every column. The identical zero initializer for the pivot and work vectors was materialized once and copied into both slots. The symbolic factorization tables were copied from constants. |
| Sparse backward substitution | A second materialization of the carry copied the entire solution vector inside the backward sweep. The vectorized C loop used 922 million instructions on YAO and 50 million on CVXQP1_M at its store alone. |
| Sparse forward and backward substitution | Both gather strict triangular coefficients. The gather selects a subset and visits it in column order. The integer table copies on either side of that gather were separate materializations. |
| Factorization retry and KKT assembly | The retry copied factor carries through staging slots. The assembly updated its work column through scatter regions, initialized the accumulation column, and initialized the output values subsequently stored by the column loop. |
| KKT solve | Refinement's disabled branch copied every retained direction to its output. Identity materializations also copied vectors passed to other calls. |
| Outer iteration and solve entry | Carried state and per-iteration helpers copied values between slots and into call arguments. Input-to-output copies and copies across actual layout conversions are also present. |

The sparse LDL work-column copies accounted for 3.72 billion instructions in YAO and 20.46 million in CVXQP1_M before the change. These counts come from the two copy sites inside each factorization's carried loop.

## Buffer decisions

- Reuse a carry slot when all reads in the loop body can still see their buffer versions. Use two alternating slots when a later write would overwrite a version before its read.
- Let a private identity copy borrow its source while that version is still available. This removes the backward substitution's copy.
- Put a private conditional argument into its matching passthrough result when it is safe to reuse the argument. A branch that changes the result computes it in a temporary and copies it out after its reads.
- Fill the selected carry slot directly when its initializer is a uniform constant. When the loop is certain to enter and replaces the carry before reading it, skip the initialization.
