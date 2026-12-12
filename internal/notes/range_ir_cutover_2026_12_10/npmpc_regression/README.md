# npmpc Hessian regression

The Range IR cutover study for [#562](https://github.com/PREDICT-EPFL/scaly/issues/562) found a slowdown in the Hessian benchmarks. The Jacobian benchmarks held their timings. This investigation uses the same sweep harness, environment and measurement lock on la015.

- [x] Bisect the N = 200 Hessian timing along the branch's first parents. Compare the generated C across the boundary.
- [x] Fix the cause in the range or program passes. Check the tests that motivated the original change.
- [x] Time the three npmpc and two decoder sizes and the chain and race-car controls. Run the full suite, snapshot check, formatting, lint and type checks.

## Starting point

The branch's first cutover commit is outside its first-parent history. Its equivalent on that history produced byte-identical N = 200 C, and both ran in about 206,700 ns. The branch head when the investigation started generated the same C and object as the final cutover study and ran in 274,957 ns in this session. Each number is the median of three fresh processes.

The pre-cutover table reported workspace in doubles and the final table reported bytes. The starting N = 200 workspace went from 12,600 doubles (100,800 bytes) to 7,200 doubles (57,600 bytes). The generated headers agree. Constant tables grew from 4,372 to 6,461 bytes.

## Bisect

Run `bash bisect.sh <good> <bad> benchmarks/results` from the repository root, with the first-parent revisions of the cutover and of the starting branch head. The script builds detached first-parent revisions using the shared environment and verifies the `scaly` import for each one. It uses one process for each midpoint. All sweeps passed the harness's numerical comparison against NumPy.

| First-parent revision | N = 200 time (ns) | Constant bytes | Workspace bytes |
| --- | ---: | ---: | ---: |
| Two revisions before the limit on cheap output pieces | 207,134 and 205,651 | 4,372 | 100,800 |
| The limit on cheap output pieces | 236,655 | 6,461 | 57,600 |
| Five later revisions before the call views | 237,549 to 253,239 | 6,461 | 57,600 |
| After the contiguous call views | 274,957 | 6,461 | 57,600 |

The N = 200 kernel objects from the limit on cheap output pieces up to the call views are byte-identical. An initial 240,000 ns cutoff classified some of those builds differently. The final bisect used 225,000 ns, between the two groups of observations.

The limit on cheap output pieces (`max_pieces` in `rangeify.py`) splits an output assembly into at most one piece per four points. The 36-entry stage output trips the limit, replacing affine stores in `lanes_1` with a loop that reads static index and predicate tables. The loop broadcasts 23 masks and evaluates both arms of each vector select. The helper adds 18 tables totaling 2,000 bytes. The good C writes the pieces directly, including zero fills and affine reads for individual groups of entries. Both kernels still use four-wide vector math.

The only compiler change between the last byte-identical revision and the starting branch head is the contiguous call views (`call_views` in `bufferize.py`). They remove the copy of the first 800 `lam_g` values and feed the stage from the caller's pointer. The removal also changes scratch slot assignment. Restoring the split alone on the branch head shrinks its tables back to 4,372 bytes but the first trial still took 296,819 ns.

## Fix

Apply the partition limit only to output assemblies with at most two floating-point operations besides selects. Reductions, floating division and expensive math still split. The Karush-Kuhn-Tucker assembly's one negation and one addition fit the limit, so it stays in one loop. The larger Hessian assembly splits and discards the inactive reads and arithmetic. The decision counts operations in the store's existing scalar walk.

Keep a private input copy when a vectorized map would otherwise read a caller-owned input through a view. On this Hessian, the copy gives Clang a separate object for the `lam_g` reads and restores the scratch slot assignment of the good build. Contiguous views still work for ordinary calls, scalar maps and vectorized maps whose source is private. Together the fixes restore 4,372 constant bytes and, at N = 200, use 100,800 workspace bytes. The first trial with the private copy and the restored split compiled to the byte-identical good kernel object.

The checks for the one-loop assembly, agreeing output consumers, contiguous call arguments and packed Hessian masks passed. The C snapshot test passed all 11 comparisons.

## Verification timings

Medians of three fresh processes on la015, pinned to CPU 3 with boost off, AVX-512 disabled and four-wide glibc vector math. The before columns use the starting revision measured in this session. All 42 processes passed the NumPy correctness check.

| Cell | Pre-cutover Range IR (ns) | Before (ns) | After (ns) | Change vs. before |
| --- | ---: | ---: | ---: | ---: |
| npmpc N = 6 | 8,286 | 10,566.3 | 8,278.5 | -21.7% |
| npmpc N = 12 | 12,234 | 14,202.6 | 12,226.1 | -13.9% |
| npmpc N = 200 | 206,466 | 274,956.5 | 205,886.2 | -25.1% |
| npmpc_decoder W = 16 | 4,994 | 6,180.0 | 4,789.2 | -22.5% |
| npmpc_decoder W = 64 | 44,479 | 42,660.2 | 44,544.8 | +4.4% |
| chain M = 3 | 17,898 | 17,823.4 | 17,910.2 | +0.5% |
| race_cars N = 50 | 8,252 | 8,135.8 | 8,224.6 | +1.1% |

W = 64 returned to within 0.15% of its pre-cutover median. Its constant tables and workspace stayed the same. Both control objects changed because they regained private input copies. Their constant tables and workspace stayed the same, and their median times moved by 0.5% and 1.1% respectively. Median N = 200 generation time moved from 919.6 to 911.1 ms. The fixed N = 200 kernel object is byte-identical to the last good revision at the bisect boundary.

The full suite finished with `5978 passed, 8 skipped, 13 xfailed in 246.62s (0:04:06)`. Ruff formatting, Ruff lint and ty passed.
