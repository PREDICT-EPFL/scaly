"""Build the shared chunk, lane and local-storage program form consumed by the C renderer."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from typing import Literal

from ...ir import program as p
from ...ir.match import Pattern, rewrite, toposort
from ...ir.program import ProgramNode, ProgramOp, RangeKind, walk_program
from ...ir.types import DType
from ...utils.names import C_MATH, NameScope
from ._common import _proc_parts, _rebuild_proc, name_scope, rebuild_program, substitute_var, trip_count


def _minimum(left: ProgramNode, right: ProgramNode) -> ProgramNode:
  return ProgramNode(ProgramOp.MINIMUM, (left, right), dtype=left.dtype)


class LaneBuilder:
  """Name and emit vector helpers without choosing which axes run in lanes."""

  def __init__(self, names: NameScope) -> None:
    self.names = names
    self.widths: dict[tuple[int, DType], tuple[str, str]] = {}
    self.helpers = 0

  def build(
    self,
    rng: ProgramNode,
    inner: list[ProgramNode],
    count: int,
    dtype: DType,
    vector_width: Literal["auto", 1, 2, 4, 8],
    spellings: NameScope,
    stride_of: Callable[[ProgramNode], int | None],
    *,
    local_owners: Collection[str] = (),
    single_group: bool = False,
    registers: Sequence[str] = (),
    register_lanes: int = 0,
  ) -> tuple[ProgramNode, list[ProgramNode]]:
    """Wrap a scheduled scalar body in chunk and lane ranges, promoting its private buffers.

    ``registers`` names the index of each register that the body handles side by side, of at most ``register_lanes`` lanes. The
    count is then a multiple of what one run of the body covers at any width.
    """
    cap = min(1 << (count - 1).bit_length(), 8 if vector_width == "auto" else vector_width)
    if registers:
      cap = min(cap, register_lanes)
    self.helpers += 1
    helper = self.names.allocate(f"lanes_{self.helpers}")
    if (cap, dtype) not in self.widths:
      key = f"{cap}_f32" if dtype.bits == 32 else str(cap)
      self.widths[cap, dtype] = (
        self.names.allocate(f"SCALY_WIDTH_{key}", generated=True),
        self.names.allocate(f"lanes_{key}_vec", suffixes=("_mem", "_st", f"_i{dtype.bits}", *(f"_{name}" for name in sorted(C_MATH)))),
      )
    width_macro, vector = self.widths[cap, dtype]
    width = p.var(width_macro)
    outer_name = spellings.allocate(f"{rng.attrs['name']}_start")
    lane_name = spellings.allocate(f"{rng.attrs['name']}_lane")
    outer, lane = p.var(outer_name), p.var(lane_name)
    if registers:
      start, stop, _ = rng.args
      indices = {name: p.add(p.add(outer, lane), p.mul(p.const_int(i), width)) for i, name in enumerate(registers)}
      valid = width
    else:
      start, stop = p.const_int(0), p.const_int(count)
      index = _minimum(p.add(outer, lane), p.const_int(count - 1))
      indices = {rng.attrs["name"]: index if rng.args[0].attrs.get("value") == 0 else p.add(rng.args[0], index)}
      valid = _minimum(width, p.sub(p.const_int(count), outer))
    lane_range = p.range_(lane_name, 0, valid, kind=RangeKind.VECTOR)
    lane_range = ProgramNode(
      lane_range.op,
      lane_range.args,
      {
        **lane_range.attrs,
        "vector_width": vector_width,
        "lane_cap": cap,
        "lane_width": width_macro,
        "lane_vector": vector,
        "lane_dtype": dtype,
      },
      dtype=lane_range.dtype,
    )

    def access(view: ProgramNode) -> ProgramNode:
      stride = stride_of(view)
      attrs = {**view.attrs, "lane_layout": "contiguous" if stride == 1 else "strided" if stride is not None else "gather", "lane_storage": cap}
      if stride is not None:
        attrs["lane_stride"] = stride
      return ProgramNode(view.op, view.args, attrs, dtype=view.dtype)

    def local_buffer(node: ProgramNode) -> ProgramNode:
      size = 1
      for dim in node.attrs["shape"]:
        size *= dim
      attrs = {**node.attrs, "shape": (size * cap,), "lane_storage": cap}
      return ProgramNode(node.op, node.args, attrs, dtype=node.dtype)

    def local_view(node: ProgramNode) -> ProgramNode:
      scalar_index = node.args[0]
      inner_index = p.add(p.mul(scalar_index, width), lane)
      attrs = {key: value for key, value in node.attrs.items() if key != "lane_stride"} | {"lane_local": True}
      # Each lane owns one element of a slot, so the lanes are contiguous only when they share the slot.
      if stride_of(node) == 0:
        attrs["lane_stride"] = 1
        attrs["lane_layout"] = "contiguous"
      else:
        attrs["lane_layout"] = "gather"
      return ProgramNode(node.op, (inner_index,), attrs, dtype=node.dtype)

    accesses = Pattern(ProgramOp.VIEW, lambda _n: True, access)
    inner = [rewrite(n, [accesses], rebuild=rebuild_program, fixpoint=False) for n in inner]
    storage = [
      Pattern(ProgramOp.BUFFER, lambda n: n.attrs["name"] in local_owners, local_buffer),
      Pattern(ProgramOp.VIEW, lambda n: n.attrs["buffer"] in local_owners, local_view),
    ]
    inner = [rewrite(n, storage, rebuild=rebuild_program, fixpoint=False) for n in inner]

    def promote(statements: list[ProgramNode]) -> list[ProgramNode]:
      kept: list[ProgramNode] = []
      for node in statements:
        if node.op == ProgramOp.BUFFER and node.attrs["name"] in local_owners:
          promoted.append(node)
        elif node.op == ProgramOp.FOR:
          children = promote(list(node.args[1:]))
          attrs = dict(node.attrs)
          kept.append(ProgramNode(node.op, (node.args[0], *children), {**attrs, "body_len": len(children)}, dtype=node.dtype))
        else:
          kept.append(node)
      return kept

    promoted: list[ProgramNode] = []
    inner = promote(inner)
    for name, index in indices.items():
      inner = [substitute_var(n, name, index) for n in inner]
    vector = p.for_(lane_range, inner)
    outer_range = p.range_(outer_name, start, stop, step=p.mul(p.const_int(max(1, len(registers))), width), kind=RangeKind.SERIAL)
    result = p.for_(outer_range, [vector])
    return ProgramNode(
      result.op,
      result.args,
      {
        **result.attrs,
        "vector_helper": helper,
        "vector_count": count // max(1, len(registers)),
        "vector_mapped": bool(rng.attrs.get("mapped")),
        **(
          {"vector_registers": len(registers)}
          if registers
          else {"vector_single": True}
          if single_group and vector_width != "auto" and count == vector_width
          else {}
        ),
      },
      dtype=result.dtype,
    ), promoted


def lower_vectors(prog: ProgramNode, reserved: Collection[str] = ()) -> ProgramNode:
  """Build helpers and lay out per-lane scratch for the loops selected by range scheduling."""
  if not any("vector_pending" in n.attrs for n in walk_program(prog)):
    return prog
  names = name_scope(prog)
  names.occupied.update(reserved)
  lanes = LaneBuilder(names)
  procs = []
  for proc in prog.args:
    params, body = _proc_parts(proc)
    spellings = name_scope(proc)
    promoted: list[ProgramNode] = []

    def lower(stmt: ProgramNode) -> ProgramNode:
      rng, *inner = stmt.args
      nodes = tuple(walk_program(p.block(*inner)))
      count = trip_count(rng)
      dtype = next((n.dtype for n in nodes if n.op in (ProgramOp.STORE, ProgramOp.ASSIGN) and n.dtype.is_floating), None)
      if not count or dtype is None:
        return p.for_(rng, inner)
      owners = {n.attrs["name"] for n in nodes if n.op == ProgramOp.BUFFER and "values" not in n.attrs}
      definitions = {n.attrs["target"]: n.args[0] for n in nodes if n.op == ProgramOp.ASSIGN and n.attrs.get("declare")}
      updated = {n.attrs["target"] for n in nodes if n.op == ProgramOp.ASSIGN and not n.attrs.get("declare")}
      registers = stmt.attrs["registers"]
      axes = registers or (rng.attrs["name"],)

      def dependencies(node: ProgramNode) -> tuple[ProgramNode, ...]:
        if node.op == ProgramOp.VAR:
          name = node.attrs["name"]
          if name in definitions and name not in axes and name not in updated:
            return (definitions[name],)
        if node.op == ProgramOp.VIEW and node.attrs["buffer"] in owners:
          return ()
        return node.args

      def index_stride(node: ProgramNode, steps: tuple[int | None, ...]) -> int | None:
        if node.op == ProgramOp.VAR:
          name = node.attrs["name"]
          return 1 if name in axes else None if name in updated else steps[0] if steps else 0
        if node.op == ProgramOp.VIEW and node.attrs["buffer"] in owners:
          return None
        if all(s == 0 for s in steps):
          return 0
        if node.op in (ProgramOp.ADD, ProgramOp.SUB) and steps[0] is not None and steps[1] is not None:
          return steps[0] + (steps[1] if node.op == ProgramOp.ADD else -steps[1])
        if node.op == ProgramOp.CAST and node.dtype == node.args[0].dtype:
          return steps[0]
        if node.op == ProgramOp.NEG and steps[0] is not None:
          return -steps[0]
        if node.op == ProgramOp.MUL:
          for a, step in zip(reversed(node.args), steps, strict=True):
            if a.op == ProgramOp.CONST_INT and step is not None:
              return int(a.attrs["value"]) * step
        return None

      strides: dict[ProgramNode, int | None] = {}

      def stride(node: ProgramNode) -> int | None:
        for dep in toposort((node,), dependencies, strides):
          strides[dep] = index_stride(dep, tuple(strides[arg] for arg in dependencies(dep)))
        return strides[node]

      result, storage = lanes.build(
        rng,
        inner,
        count,
        dtype,
        stmt.attrs["vector_pending"],
        spellings,
        lambda view: stride(view.args[0]),
        local_owners=owners,
        single_group=True,
        registers=registers,
        register_lanes=stmt.attrs["register_lanes"],
      )
      promoted.extend(ProgramNode(buf.op, buf.args, {**buf.attrs, "chunk_scope": result.attrs["vector_helper"]}, dtype=buf.dtype) for buf in storage)
      return result

    pending = Pattern(ProgramOp.FOR, lambda n: "vector_pending" in n.attrs, lower)
    memo: dict[ProgramNode, ProgramNode] = {}
    body = [rewrite(stmt, [pending], rebuild=rebuild_program, fixpoint=False, memo=memo) for stmt in body]
    insert_at = next((i for i, stmt in enumerate(body) if stmt.op != ProgramOp.BUFFER), len(body))
    body[insert_at:insert_at] = promoted
    procs.append(_rebuild_proc(proc, params, body))
  return ProgramNode(prog.op, tuple(procs), prog.attrs, dtype=prog.dtype)
