"""Run one pytest node under python -m cProfile with a fresh compilation cache."""

import os
import sys
import tempfile
from unittest.mock import patch

import pytest
import scaly.passes.range as pipeline


def main():
  lower = pipeline.lower_function_range
  lanes = []

  def profiled(*args, **kwargs):
    lanes.append(kwargs.get("vector_width", 1))
    return lower(*args, **kwargs)

  with (
    tempfile.TemporaryDirectory() as cache,
    patch.dict(os.environ, SCALY_CACHE_DIR=cache),
    patch.object(pipeline, "lower_function_range", profiled),
  ):
    code = pytest.main(["-q", "-p", "no:cacheprovider", "--range-ir", sys.argv[1]])
  print(f"pytest exit: {code}; lowering lanes: {lanes}")


if __name__ == "__main__":
  main()
