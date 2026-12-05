# Sparse solver copies under Range IR

Profiled on la015 with GCC 13.3.0, the native Scaly recipe at four lanes, Valgrind 3.22.0, and the PIQP 0.7.0 plugin's `sparse_ldlt_cond` solver. Callgrind counts one solve after setup for each build. The generated code uses the benchmark's optimization flags plus debug information.

## Results

| Problem | Lowering | Instructions per solve | Memory routine instructions | Iterations |
| --- | --- | ---: | ---: | ---: |
| YAO | Range IR before | 6,480,516,121 | 3,800,841,875 | 57 |
| YAO | Range IR after | 369,826,688 | 3,284,756 | 57 |
| YAO | Default | 397,636,761 | 49,631,175 | 57 |
| YAO | PIQP | 170,449,674 | 3,747,717 | 57 |
| CVXQP1_M | Range IR before | 953,226,162 | 100,015,111 | 12 |
| CVXQP1_M | Range IR after | 727,122,427 | 7,422,573 | 12 |
| CVXQP1_M | Default | 810,272,012 | 59,719,387 | 12 |
| CVXQP1_M | PIQP | 791,794,011 | 569,686 | 12 |

On YAO, the final factorization has no whole-buffer copy of the factor, the diagonal or the work column around its carried loop. It also drops those three fills and the output fill in the Karush–Kuhn–Tucker (KKT) assembly. The accumulation column still has a fill because its scatter reads the old value. The factor's strict triangular entries still need the permutation when the factor leaves its column-order storage. Both disabled refinement branches are empty.

CVXQP1_M uses 13 times PIQP's memory-routine instructions. The remaining zero fill of the 68,787 strict factor entries accounts for 7,154,095 instructions per solve. The bounded overwrite proof runs out of work while following the factorization's static addresses. The ragged update alone executes 5,916,341 inner iterations per factorization. Proving that range of indexed reads together would avoid walking each iteration.

Other builds and profiles kept la015 busy, so the study reports instruction counts without native solve timings.

## Reproduce

From the repository root, prepare the gitignored build directory and extract the Valgrind package there.

```sh
study=internal/notes/range_ir_copies_2026_12
mkdir -p "$study/build"
(cd "$study/build" && apt-get download valgrind && dpkg-deb -x valgrind_*.deb valgrind)
```

Build `before` on the starting compiler and `final` with this change. Build `legacy` with `--lowering default`. Run the following for each of YAO and CVXQP1_M.

```sh
uv run "$study/measure.py" build before YAO
uv run "$study/measure.py" build final YAO
uv run "$study/measure.py" build legacy YAO --lowering default
uv run "$study/measure.py" profile before YAO
uv run "$study/measure.py" profile final YAO
uv run "$study/measure.py" profile legacy YAO --lowering default
uv run "$study/measure.py" profile piqp YAO --lowering piqp
uv run "$study/audit.py" "$study/build/before/YAO"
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

- Bind consecutive in-place loop links toward their initial slot. Binding each initial toward each result allocated a slot between the links. A carry that the body replaces uses its result slot, with the original initial value available when the loop can exit before writing it. A carry that needs its previous value writes straight into the next ordinary slot.
- Use a producer's stored order for a same-order consumer. A read-only private identity copy can borrow its source until a proved mutation. This removes the backward substitution's copy without changing the substitution.
- Put a private conditional argument directly into its matching passthrough result when the conditional is its last reader. A branch that changes the result writes to temporary storage until it finishes its reads. This avoids requiring every branch to prove an in-place update.
- Fill the selected carry slot directly when its only initializer is a uniform constant. To omit the fill, follow known addresses in the lowered loop and require all entries to be written before any unwritten entry can be read. The proof keeps a fill when the addresses or control flow cannot be resolved within its bounded work.
