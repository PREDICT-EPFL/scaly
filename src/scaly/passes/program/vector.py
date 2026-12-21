"""Build the shared chunk, lane and local-storage program form consumed by the C renderer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection
from typing import Literal

from ...ir import program as p
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp, RangeKind, walk_program
from ...ir.types import DType
from ...utils.names import C_MATH, NameScope
from ._common import rebuild_program, substitute_var


# A lane helper's captured buffer views and variables, and its ordered-reduction accumulators by name.
LaneCaptures = tuple[list[ProgramNode], list[ProgramNode], dict[str, ProgramNode]]


def lane_captures(nodes: list[ProgramNode]) -> LaneCaptures:
  """Read a lane helper statement's captures from its nodes."""
  declared = {n.attrs["name"] for n in nodes if n.op == ProgramOp.BUFFER}
  buffers = {n.attrs["buffer"]: n for n in nodes if n.op == ProgramOp.VIEW and n.attrs["buffer"] not in declared}
  assigned = {n.attrs["target"] for n in nodes if n.op == ProgramOp.ASSIGN and n.attrs.get("declare")}
  accumulators = {
    n.attrs["target"]: p.view(p.buffer(n.attrs["target"], n.dtype, (1,)), [p.const_int(0)])
    for n in nodes
    if n.op == ProgramOp.ASSIGN and n.attrs.get("ordered_reduction") and n.attrs["target"] not in assigned
  }
  buffers.update(accumulators)
  local = {n.attrs["target"] for n in nodes if n.op == ProgramOp.ASSIGN}
  local.update(n.attrs["name"] for n in nodes if n.op == ProgramOp.RANGE)
  local.add("SCALY_VECTOR_WIDTH")
  local.update(n.attrs["lane_width"] for n in nodes if n.op == ProgramOp.RANGE and "lane_width" in n.attrs)
  variables = {n.attrs["name"]: n for n in nodes if n.op == ProgramOp.VAR and n.attrs["name"] not in local}
  return [buffers[name] for name in sorted(buffers)], [variables[name] for name in sorted(variables)], accumulators


def _minimum(left: ProgramNode, right: ProgramNode) -> ProgramNode:
  return ProgramNode(ProgramOp.MINIMUM, (left, right), dtype=left.dtype)


def _peak_live(body: list[ProgramNode]) -> int:
  def flatten(statements: list[ProgramNode]) -> list[ProgramNode]:
    return [node for stmt in statements for node in (flatten(list(stmt.args[1:])) if stmt.op == ProgramOp.FOR else [stmt])]

  body = flatten(body)
  definitions = {n.attrs["target"]: i for i, n in enumerate(body) if n.op == ProgramOp.ASSIGN and n.dtype.is_floating}
  last = dict(definitions)
  for i, stmt in enumerate(body):
    for node in walk_program(stmt):
      if node.op == ProgramOp.VAR and node.attrs["name"] in definitions:
        last[node.attrs["name"]] = i
  events: dict[int, int] = {}
  for name, first in definitions.items():
    events[first] = events.get(first, 0) + 1
    events[last[name] + 1] = events.get(last[name] + 1, 0) - 1
  live = peak = 0
  for i in sorted(events):
    live += events[i]
    peak = max(peak, live)
  return max(1, peak)


class LaneBuilder:
  """Name and emit vector helpers without choosing which axes run in lanes."""

  def __init__(self, names: NameScope) -> None:
    self.names = names
    self.widths: dict[tuple[tuple[int, ...], DType], tuple[str, str]] = {}
    self.helpers = 0
    self.unswitch_counts: Counter[str] = Counter()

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
    expand_index: Callable[[ProgramNode], ProgramNode] = lambda n: n,
    single_group: bool = False,
  ) -> tuple[ProgramNode, list[ProgramNode]]:
    """Wrap a scheduled scalar body in chunk and lane ranges, promoting its private buffers."""
    peak = _peak_live(inner)
    trip_cap = 1 << (count - 1).bit_length()
    fits = [w for w in (1, 2, 4, 8) if w <= trip_cap and (vector_width == "auto" or w <= vector_width)]
    caps = tuple(max(w for w in fits if peak * w <= 4 * slots or w == 1) for slots in (16, 32, 64, 256))
    cap = caps[-1]
    self.helpers += 1
    helper = self.names.allocate(f"lanes_{self.helpers}")
    if (caps, dtype) not in self.widths:
      key = "_".join(map(str, caps)) + ("_f32" if dtype.bits == 32 else "")
      self.widths[caps, dtype] = (
        self.names.allocate(f"SCALY_WIDTH_{key}", generated=True),
        self.names.allocate(f"lanes_{key}_vec", suffixes=("_mem", "_st", f"_i{dtype.bits}", *(f"_{name}" for name in sorted(C_MATH)))),
      )
    width_macro, vector = self.widths[caps, dtype]
    width = p.var(width_macro)
    outer_name = spellings.allocate(f"{rng.attrs['name']}_start")
    lane_name = spellings.allocate(f"{rng.attrs['name']}_lane")
    outer, lane = p.var(outer_name), p.var(lane_name)
    index = _minimum(p.add(outer, lane), p.const_int(count - 1))
    if rng.args[0].attrs.get("value") != 0:
      index = p.add(rng.args[0], index)
    valid = _minimum(width, p.sub(p.const_int(count), outer))
    lane_range = p.range_(lane_name, 0, valid, kind=RangeKind.VECTOR)
    lane_range = ProgramNode(
      lane_range.op,
      lane_range.args,
      {
        **lane_range.attrs,
        "vector_width": vector_width,
        "lane_cap": cap,
        "lane_caps": caps,
        "lane_width": width_macro,
        "lane_vector": vector,
        "lane_dtype": dtype,
        "peak_live": peak,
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
      expanded = expand_index(scalar_index)
      if not any(n.op == ProgramOp.VAR and n.attrs["name"] == rng.attrs["name"] for n in walk_program(expanded)):
        attrs["lane_stride"] = 1
        attrs["lane_layout"] = "contiguous"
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
          kept.append(ProgramNode(node.op, (node.args[0], *children), {**node.attrs, "body_len": len(children)}, dtype=node.dtype))
        else:
          kept.append(node)
      return kept

    promoted: list[ProgramNode] = []
    inner = promote(inner)
    vector = p.for_(lane_range, [substitute_var(n, rng.attrs["name"], index) for n in inner])
    outer_range = p.range_(outer_name, 0, count, step=width, kind=RangeKind.SERIAL)
    result = p.for_(outer_range, [vector])
    return ProgramNode(
      result.op,
      result.args,
      {
        **result.attrs,
        "vector_helper": helper,
        "vector_count": count,
        "vector_mapped": bool(rng.attrs.get("mapped")),
        **({"vector_single": True} if single_group and vector_width != "auto" and count == vector_width and min(caps) == count else {}),
      },
      dtype=result.dtype,
    ), promoted
