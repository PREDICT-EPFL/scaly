"""The hovercraft shot problem solved by a nonlinear interior-point solver written in Scaly (draft PR 698)."""
from pathlib import Path
import sys
import numpy as np
from benchmarks.harness.case import Case, Sample

HERE = Path(__file__).resolve().parent / "shot"
SOLVES = {20: (2, 0, 17, 53), 21: (10, 47, 70, 75)}  # size 20: warm, median, long and cold; size 21 is the held-out set


def _module():
  for path in (HERE, Path.cwd() / "examples"):
    if str(path) not in sys.path:
      sys.path.insert(0, str(path))
  import nipm_scaly
  return nipm_scaly


def build(n):
  return _module().shot_ipm


def sample(n, function):
  data = np.load(HERE / "sample_calls.npz")
  picks = SOLVES[n]

  def check(index, outputs):
    i = picks[index]
    assert int(outputs[2]) == 0, f"status {outputs[2]}"
    np.testing.assert_allclose(outputs[0], data["w"][i], rtol=0, atol=1e-6)
  return Sample(tuple((data["w0"][i], data["p"][i]) for i in picks), check)


CASES = (Case("shot_nipm/solve/scaly", (20,), build, sample),)
