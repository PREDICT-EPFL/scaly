import scaly as sc
from scaly.codegen import render_c_module
from scaly.viz import visualize, recordings


@sc.function
def energy(x: sc.Vector3d) -> sc.Scalar64:
  return sc.sumsqr(x)


visualize(energy, label="Energy model")
render_c_module(energy)
print(recordings()[-1]["name"])  # Energy model
