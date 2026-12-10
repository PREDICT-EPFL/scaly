"""Store constant 0/1 multiplier tables as bits."""

from __future__ import annotations

import numpy as np

from ...ir import program as p
from ...ir.match import rewrite
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.types import dtypes
from ._common import _map_procs, _proc_parts, _rebuild_proc, buffer_refs, name_scope, rebuild_program

_WORD_BITS = 8


def pack_masks(prog: ProgramNode) -> ProgramNode:
  """Pack the binary indices of 0/1 multiplier palettes into bits."""
  return _map_procs(prog, _pack_palette_masks)


def _multiplier(word: ProgramNode, bit: ProgramNode, mask: ProgramNode) -> ProgramNode:
  # Use the bit to recover the factor. The floating multiply preserves NaNs and signed zeros.
  return p.bit_select(word, bit, p.const_float(1.0, mask.dtype))


def _index_residual(data: np.ndarray) -> tuple[int, int, np.ndarray] | None:
  """Represent a nonnegative index table as an affine base plus byte-sized residuals."""
  if not data.size or data.min() < 0:
    return None
  span = len(data) - 1
  slope = max(0, (int(data[-1]) - int(data[0]) + span // 2) // max(span, 1))
  indices = np.arange(len(data), dtype=np.int64)
  for step in (0, slope) if slope else (0,):
    if step * span > np.iinfo(np.int64).max:
      continue
    diff = data - step * indices
    base = int(diff.min())
    if int(diff.max()) - base <= 255:
      return base, step, diff - base
  return None


def _pack_palette_masks(proc: ProgramNode) -> ProgramNode:
  params, body = _proc_parts(proc)
  constants = {n.attrs["name"]: n for n in body if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "constant" and "values" in n.attrs}
  palettes = {
    name
    for name, decl in constants.items()
    if decl.dtype.is_floating and decl.attrs["values"] == (0.0, 1.0) and not np.signbit(decl.attrs["values"][0])
  }
  if not palettes:
    return proc

  def loaded_table(n: ProgramNode) -> ProgramNode | None:
    return constants.get(n.args[0].attrs["buffer"]) if n.op == ProgramOp.LOAD else None

  indices = {name: np.asarray(decl.attrs["values"], dtype=np.int64) for name, decl in constants.items() if decl.dtype == dtypes.int64}
  if not indices:
    return proc

  names = name_scope(proc)
  generated: dict[tuple[int, ...], ProgramNode] = {}
  replaced: set[str] = set()
  replacements: dict[ProgramNode, ProgramNode] = {}
  mask_words: dict[str, ProgramNode] = {}
  binary: dict[str, bool] = {}

  def bytes_table(data: np.ndarray, prefix: str) -> ProgramNode:
    entries = tuple(int(v) for v in data)
    if entries not in generated:
      generated[entries] = p.const_buffer(names.allocate(prefix), dtypes.uint8, (len(entries),), entries)
    return generated[entries]

  def mask_selector(n: ProgramNode) -> ProgramNode | None:
    decl = loaded_table(n)
    if decl is None or decl.attrs["name"] not in palettes:
      return None
    selector = n.args[0].args[0]
    source = loaded_table(selector)
    if source is None or (name := source.attrs["name"]) not in indices:
      return None
    if name not in binary:
      data = indices[name]
      binary[name] = bool(data.size and data.min() >= 0 and data.max() <= 1)
    return selector if binary[name] else None

  def masked_sum(value: ProgramNode) -> dict[ProgramNode, ProgramNode]:
    terms = [value]
    masks = {}
    count = 0
    while terms:
      term = terms.pop()
      if term.op == ProgramOp.ADD:
        terms.extend(reversed(term.args))
      elif term.op == ProgramOp.MUL:
        factors = {a: selector for a in term.args if (selector := mask_selector(a)) is not None}
        if not factors:
          return {}
        masks.update(factors)
        count += 1
      elif term.op != ProgramOp.CONST_FLOAT:
        return {}
    return masks if count > 1 else {}

  def pack_mask(n: ProgramNode, selector: ProgramNode) -> None:
    if n in replacements:
      return
    name = selector.args[0].attrs["buffer"]
    if name not in mask_words:
      mask_words[name] = bytes_table(np.packbits(indices[name], bitorder="little"), "packed_mask")
    at = selector.args[0].args[0]
    if at.dtype != dtypes.int64:
      at = ProgramNode(ProgramOp.CAST, (at,), dtype=dtypes.int64)
    eight = p.const_int(_WORD_BITS)
    word = p.load(p.view(mask_words[name], [p.div(at, eight)]))
    replacements[n] = _multiplier(word, p.mod(at, eight), n)
    replaced.update((name, n.args[0].attrs["buffer"]))

  # The sparse assembly also gathers its operands and output positions. Share index maps that
  # differ by an affine offset and store their residuals as bytes when they fit.
  addresses: dict[ProgramNode, None] = {}
  for stmt in walk_program(proc):
    if stmt.op != ProgramOp.STORE or not stmt.dtype.is_floating:
      continue
    masks = masked_sum(stmt.args[1])
    if masks:
      for n, selector in masks.items():
        pack_mask(n, selector)
      addresses.update(dict.fromkeys(n.args[0] for n in walk_program(stmt) if n.op == ProgramOp.VIEW and n.dtype.is_floating))
  if not replacements:
    return proc

  residuals = {}
  for address in addresses:
    for load in walk_program(address):
      decl = loaded_table(load)
      if decl is None or (name := decl.attrs["name"]) not in indices or name in mask_words or load in replacements:
        continue
      if name not in residuals:
        residuals[name] = _index_residual(indices[name])
      if (residual := residuals[name]) is None:
        continue
      base, step, data = residual
      table = bytes_table(data, "index_delta")
      at = load.args[0].args[0]
      delta = ProgramNode(ProgramOp.CAST, (p.load(p.view(table, [at])),), dtype=dtypes.int64)
      offset = p.const_int(base)
      if step:
        offset = p.add(offset, p.mul(p.const_int(step), ProgramNode(ProgramOp.CAST, (at,), dtype=dtypes.int64)))
      replacements[load] = p.add(offset, delta) if base or step else delta
      replaced.add(name)

  result = rewrite(proc, [], rebuild=rebuild_program, memo=replacements)
  refs = buffer_refs(result)
  used = refs.reads | refs.writes
  _, body = _proc_parts(result)
  unused = replaced - used
  added = [n for n in generated.values() if n.attrs["name"] in used]
  return _rebuild_proc(proc, params, [*added, *(n for n in body if n.op != ProgramOp.BUFFER or n.attrs["name"] not in unused)])


_INDEX_OPS = {
  ProgramOp.ADD: np.add,
  ProgramOp.SUB: np.subtract,
  ProgramOp.MUL: np.multiply,
  ProgramOp.DIV: np.floor_divide,
  ProgramOp.MOD: np.remainder,
  ProgramOp.MINIMUM: np.minimum,
  ProgramOp.MAXIMUM: np.maximum,
}
