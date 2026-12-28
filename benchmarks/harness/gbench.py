from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING

from scaly.codegen.toolchain import find_c_compiler
from benchmarks.harness import NATIVE_CFLAGS, math_flags, vector_symbols

if TYPE_CHECKING:
  from benchmarks.harness.cell import Rendered


def compiler() -> tuple[str, ...]:
  command = c_compiler()
  if Path(command[0]).stem == "zig":
    return (command[0], "c++", *command[2:])
  if value := os.environ.get("CXX"):
    return (found,) if (found := shutil.which(value)) else tuple(part.strip('"') for part in shlex.split(value, posix=sys.platform != "win32"))
  return (shutil.which("clang++") or shutil.which("c++") or "c++",)


def c_compiler() -> tuple[str, ...]:
  """The compiler for the generated C kernel, which the C++ wrapper links against."""
  selected = find_c_compiler()
  if selected is not None and Path(selected.command[0]).stem == "zig":
    return (selected.command[0], "cc", *selected.command[2:])
  return (shutil.which("clang") or shutil.which("cc") or "cc",)


GBENCH_TAG = "v1.9.5"
GBENCH_REPO = "https://github.com/google/benchmark.git"


def _cmake_run(cmd: list[str], log: Path) -> None:
  try:
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
  except FileNotFoundError as e:
    raise RuntimeError(f"{cmd[0]} is required to build Google Benchmark {GBENCH_TAG}") from e
  with log.open("a") as fp:
    fp.write(f"$ {shlex.join(cmd)}\n{proc.stdout}{proc.stderr}")
  if proc.returncode:
    raise RuntimeError(f"{shlex.join(cmd[:2])} failed ({proc.returncode}), see {log}: {(proc.stderr or proc.stdout)[-400:].strip()}")


def _build_gbench(prefix: Path, header: Path, lib: Path) -> None:
  src, build = prefix / "src", prefix / "build"
  prefix.mkdir(parents=True, exist_ok=True)
  log = prefix / "build.log"
  log.write_text("")
  print(f"building Google Benchmark {GBENCH_TAG} in {prefix} (one-time)", flush=True)
  if not (src / "CMakeLists.txt").exists():
    shutil.rmtree(src, ignore_errors=True)  # a half-finished clone would otherwise poison every later run
    _cmake_run(["git", "clone", "--depth=1", "--branch", GBENCH_TAG, GBENCH_REPO, str(src)], log)
  configure = []
  if Path(c_compiler()[0]).stem == "zig":
    toolchain = prefix / "zig.cmake"
    rules = prefix / "zig-rules.cmake"
    zig = json.dumps(c_compiler()[0].replace("\\", "/"))
    toolchain.write_text(
      "\n".join(
        [
          f"set(CMAKE_{language}_COMPILER {' '.join(json.dumps(part.replace(chr(92), '/')) for part in command)})"
          for language, command in (("C", c_compiler()), ("CXX", compiler()))
        ]
        + [f"set(CMAKE_AR {zig})", f"set(CMAKE_RANLIB {zig})", f"set(CMAKE_USER_MAKE_RULES_OVERRIDE {json.dumps(rules.as_posix())})"]
      )
      + "\n"
    )
    rules.write_text(
      "\n".join(
        f'set(CMAKE_{language}_ARCHIVE_{phase} "{command}")'
        for language in ("C", "CXX")
        for phase, command in (
          ("CREATE", "<CMAKE_AR> ar qc <TARGET> <LINK_FLAGS> <OBJECTS>"),
          ("APPEND", "<CMAKE_AR> ar q <TARGET> <LINK_FLAGS> <OBJECTS>"),
          ("FINISH", "<CMAKE_RANLIB> ranlib <TARGET>"),
        )
      )
      + "\n"
    )
    configure = ["-G", "Ninja", f"-DCMAKE_TOOLCHAIN_FILE={toolchain.as_posix()}"]
  _cmake_run(
    [
      "cmake",
      "-S",
      str(src),
      "-B",
      str(build),
      "-DCMAKE_BUILD_TYPE=Release",
      *configure,
      f"-DCMAKE_INSTALL_PREFIX={prefix}",
      "-DCMAKE_INSTALL_LIBDIR=lib",  # GNUInstallDirs would pick lib64 on some distributions
      "-DBUILD_SHARED_LIBS=OFF",
      "-DBENCHMARK_ENABLE_TESTING=OFF",
      "-DBENCHMARK_ENABLE_WERROR=OFF",
    ],
    log,
  )
  _cmake_run(["cmake", "--build", str(build), "--parallel"], log)
  _cmake_run(["cmake", "--install", str(build)], log)
  shutil.rmtree(build, ignore_errors=True)
  if not (header.exists() and lib.exists()):
    raise RuntimeError(f"Google Benchmark build left no {header.name}/{lib.name} under {prefix}, see {log}")


@lru_cache(maxsize=8)
def compiler_abi(command: tuple[str, ...]) -> str:
  """Hash the compiler's name, flags and predefined macros, which carry its version, default target and C++ standard library.

  Not its path or modification time, which differ between checkouts and between fresh installs."""
  probe = "#include <cstddef>\n"  # brings in the standard library's version and ABI macros
  macros = subprocess.run([*command, "-dM", "-E", "-x", "c++", "-"], input=probe, text=True, capture_output=True, check=True).stdout
  return hashlib.sha256(json.dumps([Path(command[0]).name, *command[1:], macros]).encode()).hexdigest()


def gbench_prefix() -> Path:
  """Keep Google Benchmark's static library in the selected C++ compiler's ABI, shared by every checkout on the machine."""
  cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
  return cache / "scaly" / "gbench" / GBENCH_TAG / compiler_abi(compiler())[:12]


def gbench_flags() -> tuple[list[str], list[str]]:
  """Compile and link flags for the pinned Google Benchmark, building it on first use on this machine."""
  prefix = gbench_prefix()
  header, lib = prefix / "include" / "benchmark" / "benchmark.h", prefix / "lib" / "libbenchmark.a"
  if not (header.exists() and lib.exists()):
    # Built aside and renamed into place, so another checkout never reads a half-installed prefix.
    scratch = prefix.with_name(f"{prefix.name}.build-{os.getpid()}")
    _build_gbench(scratch, scratch / header.relative_to(prefix), scratch / lib.relative_to(prefix))
    try:
      scratch.rename(prefix)
    except OSError:
      if not (header.exists() and lib.exists()):
        raise
      shutil.rmtree(scratch)  # another checkout finished first
  return ["-I", str(prefix / "include"), "-pthread", *(["-DBENCHMARK_STATIC_DEFINE"] if sys.platform == "win32" else [])], [
    str(lib),
    *(["-lshlwapi"] if sys.platform == "win32" else []),
  ]


def _array_size(value: int) -> int:
  return max(value, 1)


def benchmark_name(rendered: Rendered) -> str:
  return f"BM_{rendered.symbol}"


def write_cpp(rendered: Rendered, out_dir: Path, input_paths: list[tuple[Path, ...]]) -> None:
  """Write the Google Benchmark wrapper for the typed ABI leaves in this cell."""
  symbol = rendered.symbol
  inputs, outputs = rendered.inputs, [type_ for type_, _ in rendered.outputs]
  benchmark = benchmark_name(rendered)
  count = len(input_paths)
  lines = [
    '#include "benchmark/benchmark.h"',
    "#include <array>",
    "#include <cstdint>",
    "#include <cstdio>",
    "#include <cstdlib>",
    "#include <cstring>",
    "#if defined(__linux__) || defined(__APPLE__)",
    "#include <pthread.h>",
    "#include <sys/mman.h>",
    "#include <unistd.h>",
    "#endif",
    f'#include "{rendered.header}"',
    "",
    "static void fail(const char* message) {",
    '  std::fprintf(stderr, "%s\\n", message);',
    "  std::exit(2);",
    "}",
    "",
    "static std::FILE* open_file(const char* path, const char* mode) {",
    "  std::FILE* file = std::fopen(path, mode);",
    '  if (!file) { std::perror(path); fail("could not open buffer file"); }',
    "  return file;",
    "}",
    "",
    "static void load(const char* path, void* data, std::size_t bytes) {",
    '  std::FILE* file = open_file(path, "rb");',
    "  if (std::fread(data, 1, bytes, file) != bytes || std::fgetc(file) != EOF || std::ferror(file))",
    '    fail("input file does not match its declared size");',
    '  if (std::fclose(file)) fail("could not close input file");',
    "}",
    "",
  ]
  for index, (_, type_, _) in enumerate(inputs):
    lines.append(f"alignas(64) static std::array<{type_.dtype.c_type}, {_array_size(type_.storage_size)}> input_{index}{{}};")
  for index, type_ in enumerate(outputs):
    lines.append(f"alignas(64) static std::array<{type_.dtype.c_type}, {_array_size(type_.storage_size)}> output_{index}{{}};")
  lines += ["", "static void load_inputs(int index) {"]
  if inputs:
    lines += [
      f"  static const char* paths[{count}][{len(inputs)}] = {{",
      *["    {" + ", ".join(json.dumps(path.name) for path in paths) + "}," for paths in input_paths],
      "  };",
      *[f"  load(paths[index][{i}], input_{i}.data(), {type_.storage_size * type_.dtype.itemsize});" for i, (_, type_, _) in enumerate(inputs)],
    ]
  lines += ["}", "", f"static {symbol}_workspace_t w;"]
  lines += [
    f"static std::array<const void*, {_array_size(len(inputs))}> arg{{{', '.join(f'input_{i}.data()' for i in range(len(inputs)))}}};",
    "",
    "static int evaluate() {",
    f"  std::array<void*, {_array_size(len(outputs))}> res{{}};",
    *[f"  res[{index}] = output_{index}.data();" for index in range(len(outputs))],
    f"  return {symbol}_abi(arg.data(), res.data(), &w);",
    "}",
    "",
    _STACK_PROBE,
    "",
    "static void write_outputs() {",
    "#if defined(__linux__) || defined(__APPLE__)",
    '  auto* report = open_file("stack.txt", "w");',
    "  constexpr std::size_t stack_size = 16 * 1024 * 1024;",
    "  const std::size_t page = sysconf(_SC_PAGESIZE);",
    "  void* region = mmap(nullptr, page + stack_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);",
    '  if (region == MAP_FAILED || mprotect(region, page, PROT_NONE)) fail("could not allocate guarded probe stack");',
    "  auto* stack = static_cast<unsigned char*>(region) + page;",
    "  std::size_t baseline = measure_stack(stack, stack_size, noop);",
    "#endif",
    f"  for (int index = 0; index < {count}; ++index) {{",
    "    load_inputs(index);",
    "#if defined(__linux__) || defined(__APPLE__)",
    "    std::size_t used = measure_stack(stack, stack_size, evaluate);",
    '    std::fprintf(report, "%zu\\n", used > baseline ? used - baseline : 0);',
    "#else",
    '    if (evaluate()) fail("nonzero ABI status");',
    "#endif",
    "    char path[64];",
    '    std::snprintf(path, sizeof(path), "output_%d.bin", index);',
    '    auto* file = open_file(path, "wb");',
    *[
      f"    if (std::fwrite(output_{i}.data(), 1, {type_.storage_size * type_.dtype.itemsize}, file) "
      f'!= {type_.storage_size * type_.dtype.itemsize}) fail("incomplete output write");'
      for i, type_ in enumerate(outputs)
    ],
    '    if (std::fclose(file)) fail("could not close output file");',
    "  }",
    "#if defined(__linux__) || defined(__APPLE__)",
    '  if (std::fclose(report)) fail("could not close stack report");',
    "  munmap(region, page + stack_size);",
    "#endif",
    "}",
    "",
    f"static void {benchmark}(benchmark::State& state) {{",
    "  load_inputs(static_cast<int>(state.range(0)));",
    "  for (auto _ : state) {",
    "    int rc = evaluate();",
    "    benchmark::DoNotOptimize(rc);",
    *[f"    benchmark::DoNotOptimize(output_{i}.data());" for i in range(len(outputs))],
    "  }",
    f"  state.SetItemsProcessed(state.iterations() * {sum(type_.storage_size for type_ in outputs)});",
    "}",
    f"BENCHMARK({benchmark})->DenseRange(0, {count - 1});",
    "",
    "int main(int argc, char** argv) {",
    '  if (argc == 2 && std::strcmp(argv[1], "--write-outputs") == 0) { write_outputs(); return 0; }',
    "  benchmark::Initialize(&argc, argv);",
    "  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;",
    "  benchmark::RunSpecifiedBenchmarks();",
    "  benchmark::Shutdown();",
    "  return 0;",
    "}",
  ]
  (out_dir / "benchmark.cpp").write_text("\n".join(lines) + "\n")


_STACK_PROBE = """\
#if defined(__linux__) || defined(__APPLE__)
struct StackProbe {
  unsigned char* stack;
  std::size_t size;
  int (*entry)();
  std::size_t used;
};

static int noop() { return 0; }

static void* probe_call(void* data) {
  auto& probe = *static_cast<StackProbe*>(data);
  // Repaint below this frame after pthread startup, whose stack use can hide small calls.
  std::size_t top = reinterpret_cast<std::uintptr_t>(__builtin_alloca(0)) - reinterpret_cast<std::uintptr_t>(probe.stack);
  if (top > probe.size) fail("stack probe could not locate its frame");
  volatile unsigned char* stack = probe.stack;
  for (std::size_t i = 0; i < top; ++i) stack[i] = 0xa5;
  if (probe.entry()) fail("nonzero ABI status");
  std::size_t unused = 0;
  while (unused < top && stack[unused] == 0xa5) ++unused;
  if (unused == 0) fail("the call used the whole probe stack");
  probe.used = top - unused;
  return nullptr;
}

static std::size_t measure_stack(unsigned char* stack, std::size_t size, int (*entry)()) {
  pthread_attr_t attributes;
  pthread_t thread;
  StackProbe probe{stack, size, entry, 0};
  if (pthread_attr_init(&attributes) || pthread_attr_setstack(&attributes, stack, size))
    fail("could not set up the stack probe");
  if (pthread_create(&thread, &attributes, probe_call, &probe) || pthread_join(thread, nullptr))
    fail("could not run the stack probe");
  pthread_attr_destroy(&attributes);
  return probe.used;
}
#endif"""


def kernel_flags() -> list[str]:
  return ["-O3", *NATIVE_CFLAGS, *math_flags(*c_compiler())[0]]


def objects(rendered: Rendered) -> list[str]:
  """The object file of each source: ``kernel.o`` for the function, ``library_<i>.o`` for the C libraries it calls."""
  return ["kernel.o", *(f"library_{index}.o" for index in range(1, len(rendered.sources)))]


def compile_kernel(rendered: Rendered, out_dir: Path, timeout: float) -> tuple[str, float | None, str, dict[str, float]]:
  """Compile the function and its C libraries with the kernel flags, the wrapper, and link them, summing each phase's time."""
  cflags, libs = gbench_flags()
  math_cflags, math_libs = math_flags(*compiler())
  commands = [
    *(
      ("kernel_compile_ms", [*c_compiler(), *kernel_flags(), "-I", str(out_dir), *flags, "-c", path, "-o", target])
      for (path, flags), target in zip(rendered.sources, objects(rendered), strict=True)
    ),
    (
      "wrapper_compile_ms",
      [
        *compiler(),
        "-O3",
        *NATIVE_CFLAGS,
        *math_cflags,
        "-std=c++17",
        "-I",
        str(out_dir),
        *cflags,
        "-c",
        "benchmark.cpp",
        "-o",
        "wrapper.o",
      ],
    ),
    (
      "link_ms",
      [
        *compiler(),
        *cflags,
        *objects(rendered),
        "wrapper.o",
        "-o",
        str(out_dir / ("benchmark.exe" if sys.platform == "win32" else "benchmark")),
        *rendered.link,
        *libs,
        *math_libs,
        "-lm",
      ],
    ),
  ]
  started = time.perf_counter()
  timings: dict[str, float] = {}
  with (out_dir / "compile.log").open("w") as log:
    for phase, cmd in commands:
      log.write(f"$ {shlex.join(cmd)}\n")
      phase_started = time.perf_counter()
      try:
        proc = subprocess.Popen(cmd, cwd=out_dir, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
      except OSError as e:
        log.write(f"{e}\n")
        return "compile_error", None, str(e), timings
      try:
        stdout, stderr = proc.communicate(timeout=max(0.001, timeout - (phase_started - started)))
      except subprocess.TimeoutExpired:
        try:
          if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            proc.kill()
          else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
          pass
        stdout, stderr = proc.communicate()
        log.write(stdout + stderr)
        return "timeout", None, f"compile > {timeout:.0f}s ({phase})", timings
      timings[phase] = timings.get(phase, 0.0) + (time.perf_counter() - phase_started) * 1000
      log.write(stdout + stderr)
      if proc.returncode:
        return "compile_error", (time.perf_counter() - started) * 1000, (stderr or stdout)[-400:].strip().replace("\n", " "), timings
  elapsed = (time.perf_counter() - started) * 1000
  symbols = sorted({symbol for name in objects(rendered) for symbol in vector_symbols(out_dir / name)})
  (out_dir / "vector-symbols.json").write_text(json.dumps(symbols, indent=2) + "\n")
  return "ok", elapsed, "", timings


def _text(value) -> str:
  return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")


def write_outputs(out_dir: Path, timeout: float = 120) -> None:
  binary = out_dir / ("benchmark.exe" if sys.platform == "win32" else "benchmark")
  command = [str(binary), "--write-outputs"]
  with (out_dir / "outputs.log").open("w") as log:
    log.write(f"$ {shlex.join(command)}\n")
    log.flush()
    # Resolve dynamic math symbols before probing, so lazy binding does not count as kernel stack.
    env = {**os.environ, "LD_BIND_NOW": "1"} if sys.platform == "linux" else None
    result = subprocess.run(command, cwd=out_dir, capture_output=True, text=True, timeout=timeout, env=env)
    log.write(result.stdout + result.stderr)
  if result.returncode:
    raise RuntimeError((result.stderr or result.stdout).strip() or f"output run exited {result.returncode}")


def run_kernel(rendered: Rendered, out_dir: Path, benchmark_min_time: str, timeout: float = 120) -> tuple[str, dict[int, float], str]:
  benchmark = benchmark_name(rendered)
  json_path = out_dir / "benchmark.json"
  cmd = [
    str(out_dir / ("benchmark.exe" if sys.platform == "win32" else "benchmark")),
    f"--benchmark_min_time={benchmark_min_time}",
    f"--benchmark_out={json_path}",
    "--benchmark_out_format=json",
    f"--benchmark_filter={benchmark}",
  ]

  def archive(stdout, stderr) -> tuple[str, str]:
    stdout, stderr = _text(stdout), _text(stderr)
    (out_dir / "run.log").write_text(f"$ {shlex.join(cmd)}\n{stderr}\n{stdout}")
    return stdout, stderr

  try:
    proc = subprocess.run(cmd, cwd=out_dir, check=True, text=True, capture_output=True, timeout=timeout)
  except subprocess.TimeoutExpired as e:
    archive(e.stdout, e.stderr)
    return "runtime_timeout", {}, f"run > {timeout:.0f}s"
  except subprocess.CalledProcessError as e:
    stdout, stderr = archive(e.stdout, e.stderr)
    note = (stderr + stdout)[-400:].strip().replace("\n", " ")
    return "runtime_error", {}, note
  archive(proc.stdout, proc.stderr)
  try:
    entries = json.loads(json_path.read_text())["benchmarks"]
    prefix = f"{benchmark}/"
    runtimes = {
      int(entry["name"].removeprefix(prefix)): float(entry["cpu_time"])
      for entry in entries
      if entry["name"].startswith(prefix) and entry["run_type"] == "iteration" and not entry.get("error_occurred")
    }
  except (ValueError, KeyError, TypeError):
    return "parse_fail", {}, "benchmark JSON contained invalid iteration data"
  return "ok", runtimes, ""
