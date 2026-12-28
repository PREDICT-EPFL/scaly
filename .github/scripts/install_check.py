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


def install(python, wheels, request, expected, staged):
  report = python.parents[1] / "install.json"
  pip(python, "install", "--only-binary", ":all:", "--find-links", wheels, "--report", report, request)
  installed = {item["metadata"]["name"].lower().replace("_", "-"): item for item in json.loads(report.read_text())["install"]}
  for name, wanted in expected.items():
    item = installed[name]
    actual = item["metadata"]["version"]
    assert actual == wanted, f"{name}: expected {wanted}, resolved {actual}"
    if name in staged:
      source = urlsplit(item["download_info"]["url"])
      filename = Path(unquote(source.path)).name
      prefix = f"{name.replace('-', '_')}-{wanted}-"
      assert source.scheme == "file" and filename.startswith(prefix) and (wheels / filename).is_file(), item["download_info"]
    print(f"{name}=={actual}", flush=True)
  pip(python, "check")


def smoke(python, script):
  env = {**os.environ, "SCALY_CACHE_DIR": str(python.parents[1] / "jit")}
  subprocess.run([python, "-I", SCRIPTS / script], env=env, check=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("wheels", type=Path, nargs="?", default=Path("dist"))
  parser.add_argument("--testpypi", nargs="+", metavar="PIN")
  args = parser.parse_args()
  core = version(ROOT)
  expected = {"scaly": core, **{name: version(ROOT / "plugins" / name) for name in PLUGINS}}
  staged = {pin.split("==", 1)[0] for pin in args.testpypi} if args.testpypi else set(expected)
  with tempfile.TemporaryDirectory(prefix="scaly-wheel-check-") as temp:
    root = Path(temp)
    core_python = environment(root / "core")
    wheels = args.wheels.resolve()
    if args.testpypi:
      wheels = root / "wheels"
      download(core_python, wheels, args.testpypi)
    install(core_python, wheels, f"scaly=={core}", {"scaly": core}, staged)
    smoke(core_python, "core_smoke.py")

    solvers_python = environment(root / "solvers")
    install(solvers_python, wheels, f"scaly[solvers]=={core}", expected, staged)
    if sys.platform == "win32":
      smoke(solvers_python, "windows_install.py")
    else:
      smoke(solvers_python, "solve_smoke.py")
      pip(solvers_python, "install", "--only-binary", ":all:", "--find-links", wheels, f"scaly[toolchain]=={core}")
      subprocess.run(
        [solvers_python, "-I", "-c", "from scaly.codegen.toolchain import find_c_compiler; assert find_c_compiler().source == 'zig-bin'"], check=True
      )
      smoke(solvers_python, "solve_smoke.py")


if __name__ == "__main__":
  main()
