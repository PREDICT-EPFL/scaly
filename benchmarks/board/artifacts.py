"""Freeze benchmark inputs and generated C, and build standalone executables from them."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "benchmarks/results/pi_zero_2026-12-21"
CROSS = ("zig", "cc", "-target", "aarch64-linux-musl", "-mcpu=cortex_a53")


def read_json(path: Path):
  return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
  path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(command, **kwargs) -> str:
  return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE, **kwargs).stdout


def benchmark_signature(fun):
  import scaly as sc
  from scaly.codegen.abi import c_ident

  # Match the benchmark harness, which passes compact storage types to its readers.
  inputs = tuple(
    (c_ident(name), sc.TensorType(typ.storage_shape, typ.dtype), layout)
    for name, typ, layout in zip(fun.input_names, fun.input_spec.types, fun.input_spec.layouts, strict=True)
  )
  outputs = tuple(
    (sc.TensorType(typ.storage_shape, typ.dtype), layout) for typ, layout in zip(fun.output_spec.types, fun.output_spec.layouts, strict=True)
  )
  return inputs, outputs


def leaf(typ):
  return dict(c_type=typ.dtype.c_type, elements=typ.storage_size, bytes=typ.storage_size * typ.dtype.itemsize)


def generate(
  name: str, selectors: list[str], dialect, width, frame_budget: int, reciprocal: bool, *, source_only: bool = False, native: bool = False
) -> None:
  from benchmarks import registry
  from benchmarks.harness.cell import codegen_deadline, write_inputs
  from scaly.codegen.abi import c_ident
  from functools import partial

  from scaly.codegen.aot import render_c_module
  from scaly.codegen.toolchain import BuildRecipe, native_recipe
  from scaly.function.model import as_concrete

  compiler = ("cc",) if native else CROSS
  if native:
    probe = native_recipe(compiler)
    resolution = "native_recipe"
  else:
    # The cross probe only supplies the AArch64 vector width and musl math policy.
    try:
      probe = native_recipe(compiler)
      if probe.vector_width != 2 or probe.vector_libm != "none":
        raise ValueError(f"unexpected AArch64 musl recipe {probe}")
      resolution = "native_recipe"
    except (OSError, subprocess.SubprocessError, ValueError):
      probe = BuildRecipe(vector_width=2, vector_libm="none")
      resolution = "explicit Cortex-A53 defaults"
  recipe = replace(
    probe,
    cpu=probe.cpu if native else "generic",
    dialect=dialect,
    vector_width=width or probe.vector_width,
    frame_budget=frame_budget,
    reciprocal=reciprocal,
  )
  settings = asdict(recipe) | dict(lang="c", casadi=False)
  render = partial(
    render_c_module,
    lang="c",
    casadi=False,
    cpu=recipe.cpu,
    dialect=recipe.dialect,
    vector_width=recipe.vector_width,
    vector_libm=recipe.vector_libm,
    reciprocal=recipe.reciprocal,
    frame_budget=recipe.frame_budget,
  )
  revision = dict(
    commit=capture(["git", "rev-parse", "HEAD"], cwd=ROOT).strip(), git_status_porcelain=capture(["git", "status", "--porcelain"], cwd=ROOT)
  )
  destination = RESULTS / "generated" / name
  cells = registry.select(selectors)
  destination.mkdir(parents=True)
  for case, sizes in cells:
    for size in sizes:
      selector = f"{case.name}:{size}"
      path = destination / case.name / str(size)
      path.mkdir(parents=True)
      start = time.perf_counter()
      with codegen_deadline(300):
        fun = as_concrete(case.build(size))
        built = time.perf_counter()
        module = render(fun)
        rendered = time.perf_counter()
        repeat = module if source_only else render(as_concrete(case.build(size)))
      source, header = module.source.encode(), module.header.encode()
      if (source, header) != (repeat.source.encode(), repeat.header.encode()):
        raise RuntimeError(f"{selector}: repeated generation changed the source or header")
      if module._libraries:
        raise ValueError(f"{selector}: board harness needs a self-contained generated C module")
      (path / module.source_name).write_bytes(source)
      (path / module.header_name).write_bytes(header)
      inputs, outputs = benchmark_signature(fun)
      paths, hashes, state_bytes = (), (), None
      if not source_only:
        sample = case.sample(size, fun)
        paths, hashes = write_inputs(path, inputs, sample.inputs)
        state_bytes = sample.state_bytes
      write_json(
        path / "meta.json",
        dict(
          **revision,
          selector=selector,
          case=case.name,
          size=size,
          symbol=c_ident(fun.name),
          source=module.source_name,
          header=module.header_name,
          inputs=[dict(name=label, **leaf(typ)) for label, typ, _ in inputs],
          outputs=[leaf(typ) for typ, _ in outputs],
          samples=[dict(files=[p.name for p in files], sha256=digest) for files, digest in zip(paths, hashes, strict=True)],
          state_bytes=state_bytes,
          workspace_bytes=module.workspace_size,
          frame_bytes=module.frame_bytes,
          source_bytes=len(source),
          source_lines=len(source.splitlines()),
          source_sha256=sha256(path / module.source_name),
          header_sha256=sha256(path / module.header_name),
          codegen_ms=(rendered - start) * 1000,
          build_ms=(built - start) * 1000,
          render_ms=(rendered - built) * 1000,
          codegen_settings=settings,
          target_command=compiler,
          recipe_resolution=resolution,
          deterministic=None if source_only else True,
        ),
      )
      print(f"{selector} -> {path}", flush=True)


def harness_header(meta) -> str:
  symbol = meta["symbol"]
  lines = [
    f'#include "{meta["header"]}"',
    f"#define SOLVE {symbol}_abi",
    f"_Alignas(64) static {symbol}_workspace_t workspace;",
  ]
  for kind in ("input", "output"):
    leaves = meta[kind + "s"]
    for i, spec in enumerate(leaves):
      for prefix in (kind, kind + "_snapshot"):
        lines.append(f"_Alignas(64) static {spec['c_type']} {prefix}_{i}[{max(1, spec['elements'])}];")
    lines.append(f"static const struct Leaf {kind}s[] = {{")
    lines.extend(f"  {{{kind}_{i}, {kind}_snapshot_{i}, {spec['bytes']}}}," for i, spec in enumerate(leaves))
    if not leaves:
      lines.append("  {0},")
    lines += ["};", f"#define N_{kind.upper()}S {len(leaves)}"]
  for kind, qualifier, name in (("input", "const ", "arg"), ("output", "", "res")):
    pointers = ", ".join(f"{kind}_{i}" for i in range(len(meta[kind + "s"]))) or "0"
    lines.append(f"static {qualifier}void *{name}[] = {{{pointers}}};")
  lines.append("static const char *const sample_paths[][sizeof(inputs) / sizeof(*inputs)] = {")
  lines.extend("  {" + (", ".join(map(json.dumps, sample["files"])) or "0") + "}," for sample in meta["samples"])
  return "\n".join([*lines, "};", ""])


def elf(path: Path, *, executable: bool, names: set[str]):
  """Read ELF64 sections and symbols without requiring binutils on macOS."""
  data = path.read_bytes()
  kind, machine, _, _, phoff, shoff, _, _, phsize, phnum, shsize, shnum, _ = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
  if data[:7] != b"\x7fELF\x02\x01\x01" or machine != 183 or kind != (2 if executable else 1):
    raise ValueError(f"{path}: expected little-endian AArch64 {'executable' if executable else 'object'}")
  if executable and (not phnum or any(struct.unpack_from("<I", data, phoff + i * phsize)[0] in (2, 3) for i in range(phnum))):
    raise ValueError(f"{path}: expected a static executable")
  sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shsize) for i in range(shnum)]
  totals = dict(text=0, rodata=0, data=0, bss=0)
  symbols = {}
  for _, section_type, flags, _, offset, size, link, _, _, stride in sections:
    if flags & 2:  # SHF_ALLOC
      category = "bss" if section_type == 8 else "text" if flags & 4 else "data" if flags & 1 else "rodata"
      totals[category] += size
    if section_type != 2:  # SHT_SYMTAB
      continue
    string_offset = sections[link][4]
    for pos in range(offset, offset + size, stride):
      index, _, _, defined, address, _ = struct.unpack_from("<IBBHQQ", data, pos)
      if defined:
        start = string_offset + index
        name = data[start : data.index(0, start)].decode()
        if name in names:
          symbols[name] = address
  if symbols.keys() != names:
    raise ValueError(f"{path}: missing symbols {names - symbols.keys()}")
  return dict(sections=totals, addresses=symbols)


def build(name: str, source: Path, native: bool, padding: int, extra: list[str]) -> None:
  compiler = ("cc",) if native else CROSS
  if native and padding:
    raise ValueError("the padding knob applies to AArch64 ELF builds")
  version = capture([*compiler, "--version"]).splitlines()[0]
  destination = RESULTS / "builds" / name
  cells = sorted(source.rglob("meta.json"))
  if not cells:
    raise ValueError(f"{source}: no generated cells")
  destination.mkdir(parents=True)
  for cell in cells:
    meta = read_json(cell)
    if not meta["samples"]:
      raise ValueError(f"{cell}: no frozen samples to build")
    path = destination / meta["case"] / str(meta["size"])
    path.mkdir(parents=True)
    inputs = [file for sample in meta["samples"] for file in sample["files"]]
    for file in ["meta.json", meta["source"], meta["header"], *inputs]:
      shutil.copy2(cell.parent / file, path / file)
    shutil.copy2(HERE / "harness.c", path)
    (path / "cell.h").write_text(harness_header(meta))
    flags = [*compiler, "-O3", "-fno-math-errno"]
    link, padded = ([] if native else ["-static"]), []
    math = ["-lmvec", "-lm"] if meta["codegen_settings"]["vector_libm"] == "glibc" else ["-lm"]
    if padding:
      (path / "padding.S").write_text(f".text\n.global scaly_board_padding\nscaly_board_padding:\n.space {padding}, 0\n")
      padded = ["padding.o"]
      link += ["-Wl,-u,scaly_board_padding"]
    commands = {
      "kernel": [*flags, *extra, "-c", meta["source"], "-o", "kernel.o"],
      "harness": [*flags, "-std=c11", "-pthread", "-c", "harness.c", "-o", "harness.o"],
      **({"padding": [*compiler, "-c", "padding.S", "-o", "padding.o"]} if padding else {}),
      "link": [*compiler, *link, *padded, "kernel.o", "harness.o", "-pthread", *math, "-o", "run"],
      "assembly": [*flags, *extra, "-S", meta["source"], "-o", "kernel.s"],
    }
    durations = {}
    with (path / "compile.log").open("w") as log:
      for step, command in commands.items():
        print(shlex.join(command), file=log, flush=True)
        started = time.perf_counter()
        subprocess.run(command, check=True, cwd=path, stdout=log, stderr=subprocess.STDOUT)
        durations[step] = (time.perf_counter() - started) * 1000
    measurements = None
    if not native:
      abi = f"{meta['symbol']}_abi"
      names = {abi, *({"scaly_board_padding"} if padding else set())}
      measurements = dict(executable=elf(path / "run", executable=True, names=names), kernel=elf(path / "kernel.o", executable=False, names={abi}))
      if padding:
        addresses = measurements["executable"]["addresses"]
        if addresses[abi] - addresses["scaly_board_padding"] < padding:
          raise ValueError(f"{path}: padding is not before the kernel")
    write_json(
      path / "build.json",
      dict(
        target="native" if native else "aarch64-linux-musl",
        compiler=version,
        commands=commands,
        step_ms=durations,
        compile_ms=sum(duration for step, duration in durations.items() if step != "assembly"),
        padding_bytes=padding,
        elf=measurements,
        files={file: sha256(path / file) for file in [meta["source"], meta["header"], "harness.c", "cell.h", "run", *inputs]},
      ),
    )
    print(f"{meta['selector']} -> {path}", flush=True)
