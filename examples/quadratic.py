from pathlib import Path
from typing import Annotated

import numpy as np

import scaly as sc
from scaly.codegen import write_module


@sc.function
def tracking_cost(x: sc.Vector2d, target: sc.Vector2d) -> Annotated[sc.Scalar64, "cost"]:
  return sc.sumsqr(x - target)


grad = sc.gradient(tracking_cost, wrt="x")
hess = sc.hessian(tracking_cost, wrt="x")
data = (np.array([3.0, 5.0]), np.array([1.0, 2.0]))
print(grad(*data))  # [4. 6.]
print(hess(*data))  # [[2. 0.]
#  [0. 2.]]

gen_dir = Path(__file__).parent / "generated"

write_module(tracking_cost, gen_dir)
write_module(grad, gen_dir)
write_module(hess, gen_dir)
