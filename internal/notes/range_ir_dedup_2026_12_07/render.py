"""Render the C snapshot corpus and small benchmark kernels through Range IR at 1, 4, 8 and auto lanes.

Usage: uv run internal/notes/range_ir_dedup_2026_12_07/render.py OUT_DIR [NAME ...]

Writes ``OUT_DIR/<name>.<lanes>.c`` and ``OUT_DIR/times.json`` (lowering and rendering seconds per
file), so two revisions can be compared with ``diff -r``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pytest import MonkeyPatch  # noqa: E402

from conftest import _route_range_ir  # noqa: E402

_route_range_ir(MonkeyPatch())

from scaly.codegen import render_c_source  # noqa: E402
from tests.test_c_snapshot import CORPUS  # noqa: E402


def _kernel(build):
  from benchmarks.harness.sweep import _descriptor_kernel

  def make():
    return _descriptor_kernel(*build())[0]

  return make


def _chain(kind: str, size: int):
  from benchmarks.problems import chain

  return lambda: (chain.chain_nlp(size, chain.HORIZON), kind)


def _race_cars(kind: str, size: int):
  def build():
    from benchmarks.problems.race_cars.closed_loop import EpisodeConfig, _race_car_nlp

    return _race_car_nlp(EpisodeConfig(horizon=size)), kind

  return build


def _npmpc(kind: str, size: int):
  def build():
    from benchmarks.harness.sweep import _npmpc_cell
    from benchmarks.problems import npmpc

    horizon, decoder, _, _ = _npmpc_cell("npmpc" if kind == "hess" else "npmpc_jac", size)
    return npmpc.npmpc_nlp(horizon, decoder), kind

  return build


def _unbumpercars(size: int):
  def build():
    from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
    from benchmarks.problems.unbumpercars.filters import build_scaly_nlp

    return build_scaly_nlp(ClosedLoopConfig(ncars=size), FilterConfig(model="dt")), "hess"

  return build


KERNELS = {
  **CORPUS,
  "chain_hess_3": _kernel(_chain("hess", 3)),
  "chain_jac_3": _kernel(_chain("jac", 3)),
  "race_cars_hess_5": _kernel(_race_cars("hess", 5)),
  "race_cars_jac_5": _kernel(_race_cars("jac", 5)),
  "npmpc_hess_6": _kernel(_npmpc("hess", 6)),
  "npmpc_jac_6": _kernel(_npmpc("jac", 6)),
  "unbumpercars_hess_2": _kernel(_unbumpercars(2)),
  "unbumpercars_hess_8": _kernel(_unbumpercars(8)),
}
LANES = (1, 4, 8, "auto")


def main() -> None:
  out = Path(sys.argv[1])
  out.mkdir(parents=True, exist_ok=True)
  names = sys.argv[2:] or list(KERNELS)
  times = {}
  for name in names:
    fun = KERNELS[name]()
    for lanes in LANES:
      started = time.perf_counter()
      source = render_c_source(fun, lanes=lanes)
      times[f"{name}.{lanes}"] = round(time.perf_counter() - started, 3)
      (out / f"{name}.{lanes}.c").write_text(source)
      print(f"{name}.{lanes}: {times[f'{name}.{lanes}']} s", flush=True)
  (out / "times.json").write_text(json.dumps(times, indent=1) + "\n")


if __name__ == "__main__":
  main()
