"""Apply the pytest Range IR route in this study's Python processes."""

import os

if os.environ.get("SCALY_STUDY_RANGE_IR") == "1":
  try:
    from conftest import _route_range_ir
    from pytest import MonkeyPatch

    _route_range_ir(MonkeyPatch())
  except Exception as error:
    raise SystemExit("Range IR benchmark routing failed") from error
