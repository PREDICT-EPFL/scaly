<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/PREDICT-EPFL/scaly/main/docs/assets/scaly-wordmark-dark.svg">
    <img alt="scaly" src="https://raw.githubusercontent.com/PREDICT-EPFL/scaly/main/docs/assets/scaly-wordmark.svg" width="320">
  </picture>
</p>

Scaly is a modelling and code-generation library for optimal control. You
describe dynamics, costs and constraints once, and use the same description from
prototyping in Python to deployment using generated C code.

```python
from typing import Annotated

import numpy as np
import scaly as sc

N = 20

type States = Annotated[sc.MatrixXd, (N + 1, 2)]
type Controls = Annotated[sc.MatrixXd, (N, 1)]

@sc.function
def defect(x: sc.Vector2d, u: sc.Vector1d, xnext: sc.Vector2d):
    return x + 0.1 * sc.concat([x[1:], u]) - xnext

@sc.problem
def multiple_shooting(trajectory: sc.Tup[States, Controls], x0: sc.Vector2d):
    xs, us = trajectory
    defects = sc.vmap(defect, N)(xs[:-1], us, xs[1:]).ravel()
    return sc.ProblemSpec(minimize=sc.sumsqr(xs) + 0.1 * sc.sumsqr(us), eq=(xs[0] - x0, defects))

solve = sc.solver(multiple_shooting, "ipopt")
(xs_opt, us_opt), *_ = solve(np.array([1.0, 0.0]))
```

Behind the scenes, scaly traces the costs, constraints and their derivatives,
generates and compiles on the fly C code to call them within the solver. You can
also generate the same C code in a specific directory so you can embed it into
an external application, either from Python:

```python
from pathlib import Path
from scaly.codegen import write_module

write_module(solve, Path("generated/"))  # generated/multiple_shooting_ipopt.h and .c
```

or from the command line, naming the module and the function in it:

```bash
uv run scaly_codegen mymodule:solve -o generated/
```

## Features

- Wrap symbolic expressions in functions that you can compose freely.
  Differentiating a function (e.g. with `sc.gradient`) creates another function.
- The input-output dependencies of a function are analyzed statically to
  generate efficient code for sparse Jacobians and Hessians.
- Repeated structure (from `sc.vmap`) stays a loop. A horizon of identical
  stages compiles to one loop body, so the generated code stays small as the
  horizon grows.
- The generated C code has a stable signature that is intentionally close to
  CasADi's for easy integration with existing tools.
- Interfaces to quadratic and nonlinear optimization solvers such as PIQP and
  IPOPT are shipped with scaly. These interfaces are implemented as separate
  packages, allowing anyone to implement a custom solver plugin.
- The core library is pure Python and only depends on NumPy and SciPy. The
  generated code is self-contained C (except for solver code that may depend on
  external libraries).

## Installation

Scaly requires Python 3.12 or newer, on Linux and on macOS for Apple silicon,
and only requires a C compiler to be pre-installed. It also runs on Windows for
x86-64 processors, where the package installs its own C compiler. Using [uv](https://docs.astral.sh/uv/):
```bash
# install just the core library
uv add scaly    
# or with an additional solver interface
uv add "scaly[ipopt]"
# or with all solvers
uv add "scaly[solvers]"
```
You can of course also use pip by replacing `uv add` with `pip install`.
These commands install the latest stable release. A pre-release is installed
only when you name its version, as in `uv add "scaly[solvers]==0.2.0a1"`.

See [Installation](https://github.com/PREDICT-EPFL/scaly/blob/main/docs/guide/installation.md) for more details.

## Documentation

The [documentation](https://github.com/PREDICT-EPFL/scaly/blob/main/docs/index.md) has a user guide, a description of how the
compiler works, benchmark results against CasADi, and the API reference.

Scaly is still in development and the public API can still change between minor
versions. See [versioning policy](https://github.com/PREDICT-EPFL/scaly/blob/main/docs/dev/versioning.md) for more details.

## Citing Scaly

Scaly is described in the preprint [Scaly: an Optimizing Compiler for Optimal
Control](https://arxiv.org/abs/2610.41762). If you use Scaly in your work,
please cite it:

```bibtex
@misc{oancea2026scaly,
  title         = {Scaly: an Optimizing Compiler for Optimal Control},
  author        = {Oancea, Tudor A. and Jones, Colin N.},
  year          = {2026},
  eprint        = {2610.41762},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY},
  doi           = {10.48550/arXiv.2610.41762},
  url           = {https://arxiv.org/abs/2610.41762},
}
```

## Acknowledgements 

Scaly is developed by Tudor A. Oancea (main developer) and Colin N. Jones (methods and math), at the
[Predictive control lab](https://www.epfl.ch/labs/la3/) from EPFL. This project is funded by the
[Swiss National Science Foundation](https://www.snf.ch) through the [NCCR
Automation](https://nccr-automation.ch) (grant agreement 51NF40_180545).

## AI usage disclosure 

This project has been substantially developed using AI coding agents (Claude,
Codex and others), under the direction and review of the authors, who are
responsible for the result.

## License

BSD-2-Clause. See [LICENSE.md](https://github.com/PREDICT-EPFL/scaly/blob/main/LICENSE.md).
