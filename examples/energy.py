from pathlib import Path

import scaly as sc
from scaly.codegen import write_module


@sc.function
def energy(x: sc.Vector3d) -> sc.Scalar64:
  return sc.sumsqr(x)


gen_dir = Path(__file__).parent / "generated"
write_module(energy, gen_dir, lang="c")
write_module(energy, gen_dir, lang="cpp")
