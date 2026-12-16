from pathlib import Path
from typing import Annotated

import numpy as np

import scaly as sc
from scaly.codegen import write_module

N = 6
type Point = Annotated[sc.VectorXd, N]
type Product = Annotated[sc.VectorXd, N - 1, "jv"]


def chain(x: sc.Expr) -> sc.Expr:
  return x[:-1].sin() * x[1:]


@sc.function
def jvp_via_sparse_jac(x: Point, v: Point) -> Product:
  return sc.to_dense(sc.sparse_jacobian(chain(x), x)) @ v


@sc.function
def jvp_native(x: Point, v: Point) -> Product:
  return sc.jvp(chain(x), x, v)


data = (np.linspace(0.1, 0.6, N), np.arange(1.0, N + 1))
print(jvp_via_sparse_jac(*data))
print(jvp_native(*data))

gen_dir = Path(__file__).parent / "generated"
write_module(jvp_via_sparse_jac, gen_dir)
write_module(jvp_native, gen_dir)
