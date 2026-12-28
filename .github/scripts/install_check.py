"""Resolve and exercise the core and solver wheels in separate clean environments."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import tomllib
import venv
from pathlib import Path
from urllib.parse import unquote, urlsplit

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
PLUGINS = ("scaly-piqp", "scaly-ipopt", "scaly-sqp", "scaly-fatrop")


def version(project):
  return tomllib.loads((project / "pyproject.toml").read_text())["project"]["version"]


def environment(path):
  venv.create(path, with_pip=True, symlinks=sys.platform != "win32")
  return path / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def pip(python, *args):
  subprocess.run([python, "-m", "pip", *args], check=True)


def download(python, wheels, pins):
  for attempt in range(10):
    try:
      pip(python, "download", "--no-deps", "--only-binary", ":all:", "--index-url", "https://test.pypi.org/simple/", "--dest", wheels, *pins)
    except subprocess.CalledProcessError:
      if attempt == 9:
        raise
      time.sleep(30)
    else:
      return


def wheel_constraints(wheels, expected, staged, constraints):
  candidates = {}
  for name in sorted(staged):
    version_prefix = f"{name.replace('-', '_')}-{expected[name]}-"
    matches = list(wheels.glob(f"{version_prefix}*.whl"))
    assert len(matches) == 1, f"Expected one wheel for {name}=={expected[name]}, found {matches}"
    candidates[name] = matches[0]
  constraints.write_text("".join(f"{name} @ {wheel.as_uri()}\n" for name, wheel in candidates.items() if name != "scaly"))
  return candidates


def install(python, constraints, request, expected, candidates):
  report = python.parents[1] / "install.json"
  pip(python, "install", "--only-binary", ":all:", "--constraint", constraints, "--report", report, request)
  installed = {item["metadata"]["name"].lower().replace("_", "-"): item for item in json.loads(report.read_text())["install"]}
  for name, wanted in expected.items():
    item = installed[name]
    actual = item["metadata"]["version"]
    assert actual == wanted, f"{name}: expected {wanted}, resolved {actual}"
    if name in candidates:
      source = urlsplit(item["download_info"]["url"])
      assert source.scheme == "file" and Path(unquote(source.path)).name == candidates[name].name, item["download_info"]
    print(f"{name}=={actual}", flush=True)
  pip(python, "check")


def smoke(python, script):
  root = python.parents[1]
  env = {**os.environ, "SCALY_CACHE_DIR": str(root / "jit")}
  subprocess.run([python, "-I", SCRIPTS / script], cwd=root, env=env, check=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("wheels", type=Path, nargs="?", default=Path("dist"))
  parser.add_argument("--testpypi", nargs="+", metavar="PIN")
  args = parser.parse_args()
  core = version(ROOT)
  expected = {"scaly": core, **{name: version(ROOT / "plugins" / name) for name in PLUGINS}}
  staged = {pin.split("==", 1)[0] for pin in args.testpypi} if args.testpypi else set(expected)
  with tempfile.TemporaryDirectory(prefix="scaly wheel check ") as temp:
    root = Path(temp)
    core_python = environment(root / "core")
    wheels = args.wheels.resolve()
    if args.testpypi:
      wheels = root / "wheels"
      download(core_python, wheels, args.testpypi)
    constraints = root / "candidate-wheels.txt"
    candidates = wheel_constraints(wheels, expected, staged, constraints)
    # Pip 25 can resolve extras from a direct wheel requirement, but fails with a direct constraint on the core.
    core_suffix = f" @ {candidates['scaly'].as_uri()}" if "scaly" in candidates else f"=={core}"
    install(core_python, constraints, f"scaly{core_suffix}", {"scaly": core}, candidates)
    smoke(core_python, "core_smoke.py")

    solvers_python = environment(root / "solvers")
    solvers_request = f"scaly[solvers]=={core}"
    if staged == expected.keys():
      pip(solvers_python, "install", "--dry-run", "--only-binary", ":all:", "--find-links", wheels, solvers_request)
    install(solvers_python, constraints, f"scaly[solvers]{core_suffix}", expected, candidates)
    if sys.platform == "win32":
      smoke(solvers_python, "windows_install.py")
    else:
      smoke(solvers_python, "solve_smoke.py")
      pip(solvers_python, "install", "--only-binary", ":all:", "--constraint", constraints, f"scaly[toolchain]{core_suffix}")
      subprocess.run(
        [solvers_python, "-I", "-c", "from scaly.codegen.toolchain import find_c_compiler; assert find_c_compiler().source == 'zig-bin'"], check=True
      )
      smoke(solvers_python, "solve_smoke.py")


if __name__ == "__main__":
  main()
