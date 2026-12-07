# Chain M=9, N=40 Hessian references

The two handwritten C kernels evaluate the same Lagrangian Hessian as the archived Monday sweep. Both process four shooting stages per AVX2 vector and store directly into the sweep's packed output.

## Problem and layout

The chain has one fixed anchor, seven freely moving masses, and one actuated end mass. Each shooting state has 45 entries, with 24 positions followed by 21 free-mass velocities. The 3 controls give the end-mass velocity, for 48 entries per stage and 1,965 decision variables including the terminal state.

The C argument order is `z[1965], p[50], lam_f[1], lam_g[1845]`. The first 45 entries of `p` hold the initial state. The remaining entries are mass, spring stiffness, rest length, gravity, and the dynamics time step, nominally `[0.033, 1.0, 0.033, -9.81, 0.2]`. The nominal objective multiplier is 1. The kernels accept the physical parameters and multipliers at runtime.

Scaly forms the shooting residual as the fourth-order Runge-Kutta (RK4) prediction minus the next state. The initial equality and the next-state term are affine. The dynamics Hessian therefore uses only the current stage's variables and its 45 multipliers in `lam_g[45*(k+1):45*(k+2)]`. The running Hessian adds diagonals from weights 2.5 on end position, 25 on velocity, and 0.1 on control, all divided by 40 and multiplied by `lam_f[0]`. The terminal Hessian has three end-position diagonals equal to `10*lam_f[0]`.

The stored lower triangle is row-major coordinate order, with ascending columns in each row. Let `q` be the eight moving mass positions and `w=(v,u)) their velocities. At the level of 3-by-3 mass blocks, `qq` and `ww` include the lower triangle within three masses of the diagonal. Each `wq` row includes masses within distance three on either side. Clipping these bands at the endpoints gives 210 `qq`, 396 `wq`, and 210 `ww` entries per stage. The complete 1,965-by-1,965 Hessian stores `40*816+3 = 32,643` entries. The terminal entries are diagonals 1941, 1942, and 1943 in zero-based indexing. The verifier checks every coordinate against both generated headers.

## Kernels

Tier 1 propagates one unit tangent per row through the reduced RK4 calculation and pulls the weighted spring curvature back with transposed link Jacobians. It widens the support by one mass at each link pass and reuses the direction scratch space for the next row.

Tier 2 contracts the spring force Hessians with the reverse RK4 weights once. For each link, it caches the local distance Jacobians and their products with the link curvature. It then assembles just the supported 3-by-3 blocks and computes only one triangle on the symmetric diagonal blocks. The two mixed blocks share the late RK4 contraction with the position and velocity blocks. Both kernels evaluate each RK4 spring distance once per stage.

## Verification

`verify.py` loads the saved Default and Range intermediate representation (IR) sweep objects in a shared library. It compares every packed entry on the saved nominal input, three distinct random perturbations of `z`, `p`, and both multipliers, and a cost-only input. It checks finite writes, untouched sentinels on both ends of the output, and agreement at exact zero entries. It also checks the Default nominal result against the sweep's archived dense reference.

Each cell reports the maximum over the entire packed output. Relative infinity-norm error divides the largest absolute error by the largest reference magnitude. The last two columns report the strict elementwise ratio `abs(error)/abs(reference)` for nonzero reference entries.

| Case | Kernel | Max absolute | Relative infinity norm | Max pointwise relative | Entries at or above 1e-11 pointwise |
| --- | --- | ---: | ---: | ---: | ---: |
| Nominal | Tier 1 | 1.110223e-16 | 1.110223e-17 | 8.536069e-10 | 102 |
| Nominal | Tier 2 | 1.110223e-16 | 1.110223e-17 | 8.551911e-10 | 102 |
| Seed 17 | Tier 1 | 5.551115e-16 | 1.332433e-16 | 4.179373e-11 | 3 |
| Seed 17 | Tier 2 | 7.216450e-16 | 1.732163e-16 | 3.884280e-11 | 3 |
| Seed 28 | Tier 1 | 1.199041e-14 | 1.069917e-15 | 1.382578e-11 | 1 |
| Seed 28 | Tier 2 | 1.243450e-14 | 1.109544e-15 | 7.194337e-12 | 0 |
| Seed 39 | Tier 1 | 3.608225e-16 | 5.424927e-16 | 9.652127e-11 | 1 |
| Seed 39 | Tier 2 | 3.330669e-16 | 5.007625e-16 | 8.196523e-11 | 1 |
| Cost only | Tier 1 | 4.336809e-19 | 4.336809e-20 | 1.734723e-16 | 0 |
| Cost only | Tier 2 | 4.336809e-19 | 4.336809e-20 | 1.734723e-16 | 0 |

The absolute and relative infinity-norm errors pass the `1e-11` gates. The opt-in `--strict-pointwise` check exits with a failure for both tiers. At nominal packed offset 31570, Default returns `9.322079969270297e-11`. A scalar long-double evaluation of the same spring pullbacks returns `9.322079971954891e-11`, a relative difference of `2.88e-10`. The Range IR sweep also exceeds the strict pointwise tolerance on one entry of seed 39.

## Static metrics

The handwritten sources use Clang 20.1.8 with `-O3 -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec`, the flags recorded in the sweep compile logs. `build.sh` takes the archived Default and Range object code and renames the exported symbols for linking.

| Kernel | C bytes | Object `.text` bytes | Caller workspace bytes | YMM instructions | Other XMM instructions | Scalar and control instructions | Approx. ops/stage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | 4,807 | 24,405 | 0 | 2,460 | 85 | 1,297 | 25,797 |
| Tier 2 | 6,564 | 21,876 | 0 | 2,491 | 70 | 692 | 15,645 |
| Default Scaly | 902,504 | 397,856 | 0 | 0 | 3,258 | 49,195 | 46,736 |
| Range IR | 3,645,299 | 923,221 | 1,249,920 | 18,354 | 16,042 | 85,312 | 67,208 |

The handwritten kernels share a 6,868-byte header. Clang reports static stack usage of 33,272 bytes for Tier 1 and 73,272 bytes for Tier 2. Neither handwritten kernel allocates caller workspace. The Range IR caller provides its generated workspace once before the timing loop.

`metrics.py` reads object sections with `size` and classifies static `objdump` instructions by register and mnemonic. YMM counts include 256-bit arithmetic, loads, stores and shuffles. The scalar column includes scalar XMM operations, integer arithmetic, and control flow. Static counts include the generated entry points and are independent of loop trip counts. The handwritten arithmetic estimates count each lane separately, use two operations for a multiply-add, include division and square root as one operation each, and omit address arithmetic, shuffles, and sign flips. The generated operation counts come from the sweep logs.

## Wave 2 timing

The binaries are already built. On la015, while Wave 2 holds `~/.scaly-measuring` with the performance governor and CPU boost disabled, run:

```sh
./run_timing.sh
```

The script pins the process to CPU 3 and writes `timing.csv` here. Each implementation gets the same nominal inputs, output buffer, indirect call, and single tail-jump adapter. The C driver rotates order over nine batches, uses at least 0.5 seconds of thread CPU time per batch, and reports median CPU and wall nanoseconds per call. The one-shot nominal correctness pass runs before the timer.

To rebuild and verify from this directory:

```sh
./build.sh
PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR="$PWD/build/uv-cache" uv run --no-sync verify.py
python3 metrics.py
build/bench_chain_north_star ../../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/chain/repeat_1/chain/scaly_M9 --check
```

The one-shot check also passed with the handwritten code built under AddressSanitizer and UndefinedBehaviorSanitizer. The measurement lock was left alone and no timing batches ran.
