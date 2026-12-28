"""Random programs give what NumPy gives when the memory they did not write holds NaN.

The runner fills the outputs, the workspace and the stack with NaN before every call, so an entry that a program reads before
writing it reaches a result. The random programs of the other tests keep their arrays on the stack. Here they keep them in the
workspace, and three programs written by hand show that each kind of memory is filled.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scaly.codegen.toolchain import find_c_compiler
from tests.compilers import c_compiler

from .programs import draw
from .run import NATIVE, check, runner

pytestmark = pytest.mark.skipif(sys.platform == "win32" or find_c_compiler() is None, reason="needs a C compiler and dlopen")


@pytest.mark.parametrize("seed", range(24))
def test_a_program_with_its_arrays_in_the_workspace(seed: int) -> None:
  check([draw(seed)], (1, "auto"), NATIVE, frame_budget=0)


# The pointer is volatile so that the C compiler cannot tell that nothing wrote the array.
_READS_BEFORE_WRITING = """#include <stddef.h>
const size_t stack_workspace_size = 0, workspace_workspace_size = 64, output_workspace_size = 0;
int stack_run(const void **arg, void **res, void *w) {
  double local[8];
  double *volatile seen = local;
  for (int i = 0; i < 8; ++i) ((double *)res[0])[i] = seen[i];
  return 0;
}
int workspace_run(const void **arg, void **res, void *w) { return *(double *)res[0] = ((double *)w)[5], 0; }
int output_run(const void **arg, void **res, void *w) { return 0; }
"""


def test_memory_that_nothing_wrote_reads_as_nan(tmp_path: Path) -> None:
  (tmp_path / "reads.c").write_text(_READS_BEFORE_WRITING)
  subprocess.run([*c_compiler(), *NATIVE, "-shared", "-fPIC", "reads.c", "-o", "library.so"], cwd=tmp_path, check=True)
  program = runner(NATIVE)
  assert program is not None
  # Each line names a program with no input, one output of that many bytes, and one run.
  asked = b"stack 0 1 1 64\nworkspace 0 1 1 8\noutput 0 1 1 8\n"
  out = subprocess.run([program, str(tmp_path / "library.so")], input=asked, capture_output=True, check=True).stdout
  assert np.isnan(np.frombuffer(out, "float64")).all() and np.isnan(np.frombuffer(out, "float32")).all()
  assert (np.abs(np.frombuffer(out, "int64")) > 2**60).all() and not np.isin(np.frombuffer(out, "uint8"), (0, 1)).any()
