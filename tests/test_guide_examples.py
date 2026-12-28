"""Run the Python examples published in the user guide."""

import builtins
from contextlib import nullcontext
import os
from pathlib import Path
import re
import shlex
import subprocess
from unittest.mock import patch

import pytest

from scaly.codegen import jit
from tests.compilers import c_compiler

GUIDE = Path(__file__).resolve().parents[1] / "docs/guide"
PAGES = {path.relative_to(GUIDE).as_posix(): path for path in sorted(GUIDE.rglob("*.md"))}
SOLVERS = {
  "getting_started.md": ("ipopt",),
  "ocp.md": ("ipopt",),
  "solver_backends.md": ("piqp", "ipopt", "sqp"),
  "solvers.md": ("piqp", "ipopt", "fatrop"),
}


@pytest.mark.parametrize("page", [pytest.param(page, marks=[pytest.mark.solver(name) for name in SOLVERS.get(page, ())]) for page in PAGES])
def test_guide_examples_run(page: str, isolated_cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  path = PAGES[page]
  source = path.read_text(encoding="utf-8")
  monkeypatch.chdir(isolated_cache)
  # Keep later tests from reusing artifacts from this page's temporary cache.
  monkeypatch.setattr(jit, "_artifact_cache", {})
  monkeypatch.setattr(jit, "_cache_epochs", {})
  namespace: dict[str, object] = {"__name__": "__main__"}
  with patch.dict(os.environ):
    for fence in re.finditer(r"^([ \t]*)(`{3,}|~{3,})[ \t]*(\S*)[^\n]*\n(.*?)^\1\2[ \t]*$", source, re.MULTILINE | re.DOTALL):
      language = fence[3]
      code = re.sub(rf"^{re.escape(fence[1])}", "", fence[4], flags=re.MULTILINE) if fence[1] else fence[4]
      line = source.count("\n", 0, fence.start(4)) + 1
      try:
        # The CasADi example loads the shared library built by this shell command.
        if page == "codegen.md" and language == "bash" and code.startswith("cc ") and "generated_casadi/" in code:
          subprocess.run([*c_compiler(), *shlex.split(code)[1:]], check=True)
        if language != "python":
          continue
        # A fence ending in "# SomeError: message" shows a failure: it must raise exactly that.
        error = re.search(r"^# (\w+Error): (.*)\Z", code.rstrip(), re.MULTILINE)
        error_name, message = error.groups() if error else (None, None)
        error_type = getattr(builtins, error_name) if error_name else None
        with pytest.raises(error_type) if error_type else nullcontext() as caught:
          exec(compile("\n" * (line - 1) + code, str(path), "exec"), namespace)
        if caught is not None:
          assert type(caught.value) is error_type
          assert str(caught.value) == message
      except (Exception, pytest.fail.Exception) as exc:
        exc.add_note(f"{language.capitalize()} fence at docs/guide/{page}:{line}")
        raise
