"""Compose symbolic functions, evaluate the result, and export its C source."""

from pathlib import Path

import numpy as np

import scaly as sc
from scaly.codegen import write_module


@sc.function
def square(x: sc.Vector3d) -> sc.Vector3d:
  return x * x


@sc.function
def energy(x: sc.Vector3d) -> sc.Scalar64:
  return square(x).sum()


print(energy(np.array([1.0, 2.0, 3.0])))  # 14.0
print(sc.gradient(energy)(np.ones(3)))  # [2. 2. 2.]
write_module(energy, Path(__file__).parent / "generated")
