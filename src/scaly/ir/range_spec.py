"""Range-dialect verifier: the rule table and ``verify_range``.

``spec_range`` holds the invariants every node must satisfy. The shared ``Rule``/``Spec`` machinery is ``ir/spec.py``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from operator import is_

from .layout import SparseLayout
from .program import SCALAR_OPS, UNARY_FN_OPS, ProgramOp
from .range import CONTROL, REDUCTIONS, AxisType, Carried, Compressed, Dense, Mapped, RangeGraph, RangeNode, RangeOp, SparseSlot, is_update, toposort
from .spec import Rule, Spec, VerifyError
from .types import DType

_SCALAR_OPS = SCALAR_OPS - {ProgramOp.CONST_INT, ProgramOp.CONST_FLOAT, ProgramOp.VAR, ProgramOp.LOAD}
_UNARY_OPS = UNARY_FN_OPS | {ProgramOp.NEG, ProgramOp.NOT, ProgramOp.ISFINITE, ProgramOp.CAST}
_COMPARISONS = frozenset({ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ, ProgramOp.NE})
_LOGIC = frozenset({ProgramOp.AND, ProgramOp.OR, ProgramOp.NOT})
_STORAGE = frozenset({RangeOp.STORE, RangeOp.SPARSE_CONTRACT})
_LOOP_AXES = frozenset({AxisType.LOOP, AxisType.VECTOR, AxisType.UNROLL})
_REDUCE_AXES = frozenset({AxisType.REDUCE, AxisType.VECTOR, AxisType.UNROLL})
_MISSING = object()
_SPEC_CHECK = Spec.check

type _CheckedControls = dict[str, tuple[RangeNode, dict[int, RangeNode]]]


def verify_range(
  stores: RangeGraph | Iterable[RangeNode], spec: Spec | None = None, *, _checked: dict[tuple[int, Spec], RangeGraph] | None = None
) -> None:
  """Topologically check ``stores`` against ``spec_range`` or ``spec``, then check roots and range scope.

  After ``scalarize``, ``spec_expanded`` also checks that no ``UNROLL`` range is left.

  A graph is checked once per spec in a lowering, however many passes or control results share it.
  """
  if spec is None:
    spec = spec_range
  checked = {} if _checked is None else _checked
  if isinstance(stores, RangeGraph):
    if (id(stores), spec) in checked:
      return
    graph, roots = stores, stores.roots
  else:
    graph, roots = None, tuple(stores)
  order = toposort(roots)
  reduction_axes = {r for n in order if n.op == RangeOp.REDUCE for r in n.args[2:]}
  controls: _CheckedControls = {}
  for node in order:
    if (
      node.op == RangeOp.RANGE
      and isinstance(node.attrs.get("domain"), Carried)
      and node.attrs.get("axis_type") == AxisType.VECTOR
      and node not in reduction_axes
    ):
      raise VerifyError(
        "verify_range: node op=range failed rule 'range-attrs': a Carried range may be VECTOR only in an unordered REDUCE; a CARRIED_LOOP never splits"
      )
    control = node.op in CONTROL
    result = _check_control(node, spec, controls) if control else spec.check(node)
    if result is not None:
      rule, diag = result
      raise VerifyError(f"verify_range: node op={node.op.value} failed rule {rule.description!r}: {diag}")
    if control:
      for nested in (*node.attrs.get("branches", ()), node.attrs.get("body"), node.attrs.get("cond")):
        if nested is not None and (id(nested), spec) not in checked:
          verify_range(nested, spec, _checked=checked)
      if "range" in node.attrs:
        rng = node.attrs["range"]
        result = spec.check(rng)
        if result is not None:
          rule, diag = result
          raise VerifyError(f"verify_range: node op=range failed rule {rule.description!r}: {diag}")
  controls.clear()
  for node in roots:
    if node.op != RangeOp.STORE:
      raise VerifyError(f"verify_range: node op={node.op.value} failed rule 'store-roots': root must be a STORE")
  buffers: dict[str, RangeNode] = {}
  for node in order:
    if node.op == RangeOp.PARAM and buffers.setdefault(node.attrs["name"], node) is not node:
      raise VerifyError(f"verify_range: node op=param failed rule 'buffer-names': two buffers are named {node.attrs['name']!r}")
  _verify_scope(order)
  if graph is not None:
    # Keep the graph alive so a later pass cannot reuse its identity.
    checked[id(graph), spec] = graph


def _is_value(n: RangeNode) -> bool:
  return n.op not in {RangeOp.PARAM, *CONTROL, *_STORAGE} and not (n.op == RangeOp.CONST and "values" in n.attrs)


def _dtype_is_dtype(n: RangeNode) -> str | None:
  if not isinstance(n.dtype, DType):
    return f"dtype is {type(n.dtype).__name__}, expected DType"
  return None


def _op_in_dialect(n: RangeNode) -> str | None:
  if not (isinstance(n.op, RangeOp) or isinstance(n.op, ProgramOp) and n.op in _SCALAR_OPS):
    return "op must be a RangeOp or a scalar ProgramOp other than CONST_INT, CONST_FLOAT, VAR and LOAD"
  return None


def _param_attrs(n: RangeNode) -> str | None:
  if n.args or not isinstance(n.attrs.get("name"), str):
    return "PARAM takes no args and requires a string 'name'"
  size = n.attrs.get("size")
  if not isinstance(size, int) or size < 0:
    return "PARAM 'size' must be a nonnegative integer"
  if n.attrs.get("kind") not in {"input", "output", "private"}:
    return "PARAM 'kind' must be input, output or private"
  return None


def _const_attrs(n: RangeNode) -> str | None:
  if n.args or ("value" in n.attrs) == ("values" in n.attrs):
    return "CONST takes no args and requires exactly one of 'value' and 'values'"
  if "values" in n.attrs:
    values = n.attrs["values"]
    if not isinstance(values, bytes) or len(values) % n.dtype.itemsize:
      return "CONST 'values' must be bytes with a whole number of dtype entries"
  else:
    value = n.attrs["value"]
    if not (
      n.dtype.is_bool
      and isinstance(value, bool)
      or n.dtype.is_integer
      and isinstance(value, int)
      and not isinstance(value, bool)
      or n.dtype.is_floating
      and isinstance(value, float)
    ):
      return f"CONST 'value' must be a Python scalar of dtype {n.dtype}'s kind"
  return None


def _range_attrs(n: RangeNode) -> str | None:
  if not n.dtype.is_integer or not isinstance(n.attrs.get("id"), int) or not isinstance(n.attrs.get("axis_type"), AxisType):
    return "RANGE requires integer dtype, integer 'id' and AxisType 'axis_type'"
  domain = n.attrs.get("domain")
  if isinstance(domain, (Dense, Mapped, Carried)):
    if not isinstance(domain.length, int) or domain.length < 0:
      return "Dense RANGE takes no args and requires a nonnegative integer length"
    if isinstance(domain, Carried) and n.args:
      if (
        not domain.trip
        or len(n.args) not in ({1, 2} if n.attrs["axis_type"] == AxisType.VECTOR else {1})
        or any(not _is_value(a) or not (a.dtype.is_integer or a.dtype.is_bool and domain.length == 1) for a in n.args)
      ):
        return "Carried RANGE takes an integer trip count, or a test for one step, and, for VECTOR, an optional integer chunk origin"
    elif n.args:
      return "Dense and Mapped RANGE take no args"
    if isinstance(domain, Carried) and (
      n.attrs["axis_type"] not in {AxisType.CARRIED, AxisType.REDUCE, AxisType.UNROLL, AxisType.VECTOR, AxisType.LOOP}
      or n.attrs["axis_type"] == AxisType.LOOP
      and not n.args
      or not isinstance(domain.trip, bool)
      or not isinstance(domain.cond, bool)
    ):
      return "Carried RANGE requires AxisType.CARRIED, REDUCE, UNROLL, VECTOR or, with a trip count, LOOP, and boolean trip and cond flags"
  elif isinstance(domain, SparseSlot):
    if n.args or not isinstance(domain.layout, SparseLayout):
      return "SparseSlot RANGE takes no args and requires a SparseLayout"
  elif isinstance(domain, Compressed):
    if len(n.args) != 1 or not _is_value(n.args[0]) or not n.args[0].dtype.is_integer:
      return "Compressed RANGE takes one integer value for its outer position"
    ptr = domain.ptr
    if not isinstance(ptr, tuple) or not ptr or any(not isinstance(p, int) or p < 0 for p in ptr):
      return "Compressed RANGE requires a nonempty tuple of nonnegative integer pointers"
    if any(a > b for a, b in zip(ptr, ptr[1:])):
      return "Compressed RANGE pointers must be nondecreasing"
  else:
    return "RANGE 'domain' must be Dense, SparseSlot, Compressed, Mapped or Carried"
  return None


def _index_operands(n: RangeNode) -> str | None:
  if len(n.args) != 2:
    return "INDEX takes a source and a position"
  source, position = n.args
  if source.op not in {RangeOp.PARAM, *CONTROL, *_STORAGE} and not (source.op == RangeOp.CONST and "values" in source.attrs):
    return "INDEX source must be a PARAM, storage op, call or table CONST"
  if source.op == RangeOp.PARAM and source.attrs["kind"] != "input":
    return "INDEX reads an output or private buffer through the STORE that writes it"
  if not _is_value(position) or not position.dtype.is_integer:
    return "INDEX position must be an integer value"
  if n.dtype != source.dtype:
    return "INDEX dtype must match its source"
  return None


def _check_control(n: RangeNode, spec: Spec, checked: _CheckedControls) -> tuple[Rule, str] | None:
  if type(spec) is not Spec or Spec.check is not _SPEC_CHECK or "check" in vars(spec):
    return spec.check(n)
  for rule in spec.candidates(n.op):
    diag = _control_operands(n, checked) if rule.check is _control_operands else rule.check(n)
    if diag is not None:
      return rule, diag
  return None


def _same_items(a: object, b: object) -> bool:
  return a is b or isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and all(map(is_, a, b))


def _same_invocation(n: RangeNode, previous: RangeNode) -> bool:
  if n.op is not previous.op or not _same_items(n.args, previous.args) or len(n.attrs) != len(previous.attrs):
    return False
  # RangeNode freezes each result's tuples separately. Check the contents by identity
  # so a value that compares equal but has the wrong type cannot bypass validation.
  for name, value in previous.attrs.items():
    if name in {"output", "size"}:
      continue
    other = n.attrs.get(name, _MISSING)
    if name == "outputs" and isinstance(value, tuple) and isinstance(other, tuple) and len(value) == len(other):
      if all(map(_same_items, value, other)):
        continue
    elif _same_items(value, other):
      continue
    return False
  return True


def _control_result(n: RangeNode, buffers: dict[int, RangeNode]) -> str | None:
  if n.attrs.get("output") not in buffers:
    return "control result must select one of the distinct output slots"
  buf = buffers[n.attrs["output"]]
  if buf.dtype != n.dtype or buf.attrs["size"] != n.attrs.get("size"):
    return "control result dtype and size must match its selected buffer"
  return None


def _control_operands(n: RangeNode, checked: _CheckedControls | None = None) -> str | None:
  outputs = n.attrs.get("outputs")
  invocation = n.attrs.get("invocation")
  if not isinstance(invocation, str) or not isinstance(outputs, tuple) or not outputs:
    return "control boundary requires an invocation name and output buffers"
  if checked is not None and len(outputs) > 1 and (cached := checked.get(invocation)) is not None and _same_invocation(n, cached[0]):
    return _control_result(n, cached[1])
  if any(
    not isinstance(pair, tuple)
    or len(pair) != 2
    or not isinstance(pair[0], int)
    or not isinstance(pair[1], RangeNode)
    or pair[1].op != RangeOp.PARAM
    or pair[1].attrs.get("kind") != "private"
    for pair in outputs
  ):
    return "control outputs must pair distinct integer slots with private PARAM buffers"
  buffers = dict(outputs)
  if any(_param_attrs(buf) is not None for buf in buffers.values()):
    return "control output buffers must have valid PARAM attributes"
  if len(buffers) != len(outputs):
    return "control result must select one of the distinct output slots"
  if (diag := _control_result(n, buffers)) is not None:
    return diag
  # The test under which the statement runs, if any, comes last.
  args = n.args[:-1] if n.args and n.args[-1].op == RangeOp.RANGE and n.args[-1].attrs["domain"] == Carried(1, trip=True) else n.args
  if any(a.op not in {RangeOp.PARAM, *CONTROL, RangeOp.STORE} for a in args):
    return "control inputs must be buffers or stored results"
  kind = n.attrs.get("kind")
  if kind not in {"call", "extern", "print", "cond", "loop"}:
    return "CALL kind must be call, extern, print, cond or loop"
  if kind in {"call", "extern"} and not isinstance(n.attrs.get("callee"), str):
    return "CALL requires a callee symbol"
  if kind == "print" and (not args or not isinstance(n.attrs.get("format"), str) or len(n.attrs.get("shapes", ())) != len(args)):
    return "print CALL requires a format and one shape per input"
  if kind == "cond" and (
    not args
    or not isinstance(n.attrs.get("branches"), tuple)
    or not n.attrs["branches"]
    or any(not isinstance(g, RangeGraph) for g in n.attrs["branches"])
    or not isinstance(n.attrs.get("branch_symbols"), tuple)
    or len(n.attrs["branch_symbols"]) != len(n.attrs["branches"])
    or any(not isinstance(s, str) for s in n.attrs["branch_symbols"])
  ):
    return "conditional CALL requires a selector, branch graphs and their symbols"
  if kind == "loop":
    rng, body, cond = n.attrs.get("range"), n.attrs.get("body"), n.attrs.get("cond")
    if (
      not isinstance(rng, RangeNode)
      or rng.op != RangeOp.RANGE
      or not isinstance(body, RangeGraph)
      or cond is not None
      and not isinstance(cond, RangeGraph)
    ):
      return "loop requires a range, body graph and optional condition graph"
    domain = rng.attrs.get("domain")
    if not isinstance(domain, Carried if n.op == RangeOp.CARRIED_LOOP else Mapped):
      return "loop range domain must match its carried or mapped boundary"
    if isinstance(domain, Carried) and rng.attrs["axis_type"] == AxisType.VECTOR:
      return "a Carried range may be VECTOR only in an unordered REDUCE; a CARRIED_LOOP never splits"
    if isinstance(domain, Mapped) and rng.attrs["axis_type"] not in _LOOP_AXES:
      return "a mapped loop range has AxisType.LOOP, VECTOR or UNROLL"
    nc = n.attrs.get("n_carry")
    if not isinstance(nc, int) or nc < 0 or nc > len(args) or nc > len(body.outputs):
      return "loop carry count must fit its inputs and body outputs"
    if len(n.attrs.get("starts", ())) != len(n.attrs.get("strides", ())):
      return "loop starts and strides must have equal lengths"
    ns = len(n.attrs["starts"])
    indexed = n.attrs.get("index")
    if not isinstance(indexed, bool) or len(body.inputs) != nc + indexed + ns or len(args) not in {nc + ns, nc + ns + 1}:
      return "loop arguments must match its carry, index and sliced input slots"
    if domain.length != n.attrs.get("length") or not isinstance(n.attrs.get("reverse"), bool):
      return "loop range length and direction must match its invocation"
    if isinstance(domain, Mapped) and (nc or cond is not None or indexed or n.attrs["reverse"] or len(args) != ns):
      return "mapped loop must have independent, forward, static invocations"
    if isinstance(domain, Carried) and (domain.trip != (len(args) > nc + ns) or domain.cond != (cond is not None)):
      return "carried domain trip and condition flags must match its invocation"
    if cond is not None and (
      len(cond.inputs) != len(body.inputs) or not cond.outputs or not cond.outputs[0].dtype.is_bool or cond.outputs[0].attrs.get("size") != 1
    ):
      return "loop condition must take the body inputs and return a scalar bool"
    sizes = n.attrs.get("sizes", ())
    if len(sizes) != len(body.outputs) or any(
      not isinstance(size, int) or max(size, 1) != buf.attrs.get("size") for size, buf in zip(sizes, body.outputs, strict=True)
    ):
      return "loop result sizes must match its body output buffers"
  elif n.op == RangeOp.CARRIED_LOOP:
    return "CARRIED_LOOP requires kind loop"
  graphs = (*n.attrs.get("branches", ()), n.attrs.get("body"), n.attrs.get("cond"))
  for graph in graphs:
    if graph is None:
      continue
    if any(
      buf.op != RangeOp.PARAM or buf.attrs.get("kind") != intent or _param_attrs(buf) is not None
      for bufs, intent in ((graph.inputs, "input"), (graph.outputs, "output"))
      for buf in bufs
    ):
      return "nested graph parameters must be input and output PARAM buffers"
    if len(graph.outputs) != len(graph.stores):
      return "nested graph must have one store per output"
    for buf, root in zip(graph.outputs, graph.stores, strict=True):
      while root.op == RangeOp.STORE:
        root = root.args[0]
      if root is not buf:
        return "nested graph store must write its declared output buffer"
    if kind == "cond" and (
      len(graph.inputs) != len(args) - 1
      or any(buf.dtype != a.dtype or buf.attrs["size"] != _extent(a) for buf, a in zip(graph.inputs, args[1:], strict=True))
    ):
      return "conditional branch arguments must match its operands in number, dtype and size"
    if kind == "cond" and any(
      i >= len(graph.outputs) or buf.dtype != graph.outputs[i].dtype or buf.attrs["size"] != graph.outputs[i].attrs["size"]
      for i, buf in buffers.items()
    ):
      return "conditional branch outputs must match its result buffers"
  if checked is not None and len(outputs) > 1:
    checked[invocation] = n, buffers
  return None


def _extent(n: RangeNode) -> int:
  while n.op == RangeOp.STORE:
    n = n.args[0]
  return n.attrs["size"]


def _reduce_operands(n: RangeNode) -> str | None:
  if len(n.args) < 3 or n.attrs.get("kind") not in REDUCTIONS:
    return "REDUCE takes start, body and at least one range, with kind add, sub, max, min, any or all"
  if (n.attrs["kind"] in {"any", "all"}) != n.dtype.is_bool:
    return "REDUCE requires boolean operands for any and all, and numeric operands for other kinds"
  if n.attrs["kind"] == "sub" and n.attrs.get("ordered") is not True:
    return "subtraction REDUCE must preserve sequential order"
  start, body, *loops = n.args
  if any(not _is_value(a) or a.dtype != n.dtype for a in (start, body)):
    return "REDUCE start and body must be values of its dtype"
  if any(r.op != RangeOp.RANGE or r.attrs["axis_type"] not in _REDUCE_AXES for r in loops) or len(set(loops)) != len(loops):
    return "REDUCE ranges must be distinct and have AxisType.REDUCE, VECTOR or UNROLL"
  if n.attrs.get("ordered") and any(r.attrs["axis_type"] == AxisType.VECTOR for r in loops):
    return "an ordered REDUCE keeps its order and is never split into lanes"
  return None


def _store_operands(n: RangeNode) -> str | None:
  if len(n.args) < 3:
    return "STORE takes dest, position, value and optional ranges"
  dest, position, value, *loops = n.args
  if any(r.op == RangeOp.RANGE and isinstance(r.attrs.get("domain"), Carried) and r.attrs.get("axis_type") == AxisType.VECTOR for r in loops):
    return "a Carried range may be VECTOR only in an unordered REDUCE; a STORE cannot bind it"
  if not (dest.op == RangeOp.STORE or dest.op == RangeOp.PARAM and dest.attrs["kind"] in {"output", "private"}) or dest.dtype != n.dtype:
    return "STORE dest must be an output or private PARAM, or a STORE, of its dtype"
  if not _is_value(position) or not position.dtype.is_integer:
    return "STORE position must be an integer value"
  if not _is_value(value) or value.dtype != n.dtype:
    return "STORE value must be a value of its dtype"
  if n.attrs.get("combine", "add") not in {"add", "max", "min"} or is_update(n) and dest.op != RangeOp.STORE:
    return "a STORE that combines takes add, max or min, and an update writes over another STORE"
  if any(r.op != RangeOp.RANGE or r.attrs["axis_type"] not in _LOOP_AXES for r in loops) or len(set(loops)) != len(loops):
    return "STORE ranges must be distinct and have AxisType.LOOP, VECTOR or UNROLL"
  return None


def _scalar_operands(n: RangeNode) -> str | None:
  arity = 1 if n.op in _UNARY_OPS else 3 if n.op == ProgramOp.SELECT else 2
  if len(n.args) != arity:
    return f"{n.op.value} expects {arity} args, got {len(n.args)}"
  if any(not _is_value(a) for a in n.args):
    return f"{n.op.value} takes only value operands"
  if n.op in _COMPARISONS:
    if not n.dtype.is_bool or n.args[0].dtype != n.args[1].dtype:
      return f"{n.op.value} takes two operands of one dtype and gives bool"
  elif n.op in _LOGIC:
    if not n.dtype.is_bool or any(not a.dtype.is_bool for a in n.args):
      return f"{n.op.value} takes and gives bool"
  elif n.op == ProgramOp.ISFINITE:
    if not n.dtype.is_bool or not n.args[0].dtype.is_floating:
      return "ISFINITE takes a floating operand and gives bool"
  elif n.op == ProgramOp.SELECT:
    if not n.args[0].dtype.is_bool or any(a.dtype != n.dtype for a in n.args[1:]):
      return "SELECT takes a bool condition and two values of its dtype"
  elif n.op != ProgramOp.CAST:
    if any(a.dtype != n.dtype for a in n.args):
      return f"{n.op.value} takes operands of its dtype"
    if n.op in {ProgramOp.MOD, ProgramOp.FLOORDIV, ProgramOp.FLOORMOD} and not n.dtype.is_integer:
      return f"{n.op.value} takes and gives integers"
  return None


def _sparse_contract_operands(n: RangeNode) -> str | None:
  if not n.args or any(a.op != RangeOp.STORE for a in n.args):
    return "SPARSE_CONTRACT takes nonempty STORE regions"
  outer, result = n.attrs.get("outer"), n.attrs.get("result")
  if not isinstance(outer, int) or outer < 0 or not isinstance(result, int) or not 0 <= result < len(n.args):
    return "SPARSE_CONTRACT requires nonnegative 'outer' and a valid 'result' region"
  prefix = n.args[0].args[3 : 3 + outer]
  if len(prefix) != outer or any(a.args[3 : 3 + outer] != prefix for a in n.args):
    return "SPARSE_CONTRACT regions must share their outer range prefix"
  if n.args[result].dtype != n.dtype:
    return "SPARSE_CONTRACT dtype must match its result region"
  return None


def _verify_scope(order: Sequence[RangeNode]) -> None:
  """Every range is bound once around its uses: ``free`` holds the ranges a node reads unbound, and
  ``bound`` those bound inside it, up to the STORE nodes it reads, which bind their own."""
  free: dict[RangeNode, set[RangeNode]] = {}
  bound: dict[RangeNode, set[RangeNode]] = {}
  for node in order:
    if node.op in {RangeOp.REDUCE, RangeOp.STORE}:
      offset = 2 if node.op == RangeOp.REDUCE else 3
      start, *body = node.args[:offset]
      loops = node.args[offset:]
      inner = set().union(*(bound[a] for a in body))
      if again := inner.intersection(loops):
        uid = min(r.attrs["id"] for r in again)
        raise VerifyError(f"verify_range: node op={node.op.value} failed rule 'range-scope': range {uid} is bound again inside it")
      bound[node] = set() if node.op == RangeOp.STORE else bound[start] | inner | set(loops)
      free[node] = free[start] | (set().union(*(free[a] for a in body)) - set(loops))
      for k, rng in enumerate(loops):
        outer = set().union(*(free[a] for a in rng.args))
        if late := outer.intersection(loops[k:]):
          uid = min(r.attrs["id"] for r in late)
          raise VerifyError(
            f"verify_range: node op={node.op.value} failed rule 'range-scope': "
            f"range {rng.attrs['id']} depends on range {uid} bound at the same position or later"
          )
        free[node] |= outer.difference(loops[:k])
      if node.op == RangeOp.STORE and free[node]:
        uid = min(r.attrs["id"] for r in free[node])
        raise VerifyError(f"verify_range: node op={node.op.value} failed rule 'range-scope': range {uid} escapes the store")
    else:
      bound[node] = set().union(*(bound[a] for a in node.args))
      free[node] = set().union(*(free[a] for a in node.args)) - (set(node.args) if node.op in CONTROL else set())
      if node.op == RangeOp.RANGE:
        free[node].add(node)


spec_range = Spec(
  [
    Rule(None, "dtype-is-DType", _dtype_is_dtype),
    Rule(None, "op-in-dialect", _op_in_dialect),
    Rule(RangeOp.PARAM, "param-attrs", _param_attrs),
    Rule(RangeOp.CONST, "const-attrs", _const_attrs),
    Rule(RangeOp.RANGE, "range-attrs", _range_attrs),
    Rule(RangeOp.INDEX, "index-operands", _index_operands),
    Rule(RangeOp.REDUCE, "reduce-operands", _reduce_operands),
    Rule(RangeOp.STORE, "store-operands", _store_operands),
    Rule(RangeOp.CALL, "call-operands", _control_operands),
    Rule(RangeOp.CARRIED_LOOP, "carried-loop-operands", _control_operands),
    Rule(RangeOp.SPARSE_CONTRACT, "sparse-contract-operands", _sparse_contract_operands),
    *(Rule(op, "scalar-operands", _scalar_operands) for op in _SCALAR_OPS),
  ]
)


def _expanded(n: RangeNode) -> str | None:
  if n.attrs["axis_type"] == AxisType.UNROLL:
    return "no UNROLL range is left after scalarize"
  return None


spec_expanded = spec_range.merge(Spec([Rule(RangeOp.RANGE, "expanded", _expanded)]))
