"""Time Range IR lowering and rendering of the chain M=9 Hessian at four lanes.

Usage: uv run internal/notes/range_ir_dedup_2026_12_07/chain_time.py [SIZE]
Prints the seconds from a built Hessian graph to its C source, and the source's size in bytes.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pytest import MonkeyPatch  # noqa: E402

from conftest import _route_range_ir  # noqa: E402

_route_range_ir(MonkeyPatch())

from benchmarks.harness.sweep import _descriptor_kernel  # noqa: E402
from benchmarks.problems import chain  # noqa: E402
from scaly.codegen import render_c_source  # noqa: E402

size = int(sys.argv[1]) if len(sys.argv) > 1 else 9
kernel = _descriptor_kernel(chain.chain_nlp(size, chain.HORIZON), "hess")[0]
started = time.perf_counter()
source = render_c_source(kernel, lanes=4)
print(f"chain_hess_{size}.4\t{time.perf_counter() - started:.2f} s\t{len(source)} bytes")
