"""Hand-built carried ranges survive the program optimizations that assume independent trips."""

from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp
from scaly.ir.types import dtypes


def _range(name, count):
  rng = p.range_(name, 0, count)
  return ProgramNode(rng.op, rng.args, {**rng.attrs, "carried": True}, dtype=rng.dtype)


def _exit_loop(rng, body):
  loop = p.for_(rng, body)
  return ProgramNode(loop.op, loop.args, {**loop.attrs, "exit_var": True}, dtype=loop.dtype)


def _proc(name, params, body, **attrs):
  raw = p.proc(name, params, body)
  return ProgramNode(raw.op, raw.args, {**raw.attrs, **attrs}, dtype=raw.dtype)


def _hoist_program(*, nested=False, effect=False, scalar=False):
  x, weights, out = (p.buffer(name, dtypes.float64, (1,)) for name in ("x", "weights", "out"))
  temp = p.buffer("temp", dtypes.float64, (1,), address_space="private")
  at = lambda buf: p.view(buf, [p.const_int(0)])
  fixed = p.store(at(temp), p.mul(p.load(at(weights)), p.load(at(weights))))
  result = p.store(at(out), p.mul(p.load(at(temp)), p.load(at(x))))
  body = [temp, fixed, result]
  if nested:
    state = p.buffer("state", dtypes.float64, (1,), address_space="private")
    count = p.buffer("count", dtypes.int64, (1,), address_space="private")
    loop = _exit_loop(_range("j", 3), [p.store(at(state), p.mul(p.load(at(state)), p.load(at(weights))))])
    # The exit variable is also a scalar dependency, invisible to buffer-only invariant analysis.
    result = p.store(p.view(out, [p.sub(p.load(at(count)), p.const_int(3))]), p.mul(p.load(at(state)), p.load(at(x))))
    body = [temp, state, count, fixed, p.store(at(state), p.load(at(temp))), loop, p.store(at(count), p.var("j")), result]
    if scalar:
      carry = p.var("carry", dtypes.float64)
      loop = _exit_loop(_range("j", 3), [p.assign("carry", p.mul(carry, p.load(at(weights))))])
      result = p.store(p.view(out, [p.sub(p.load(at(count)), p.const_int(3))]), p.mul(carry, p.load(at(x))))
      body = [temp, count, fixed, p.assign("carry", p.load(at(temp)), declare=True), loop, p.store(at(count), p.var("j")), result]
  if effect:
    body.insert(1, p.print_(["weight=", "\n"], [p.load(at(weights))]))
  stage = _proc("stage", [x, weights, out], body, input_count=2)
  xs, ys = (p.buffer(name, dtypes.float64, (4,)) for name in ("xs", "ys"))
  call = ProgramNode(
    ProgramOp.CALL, (p.view(xs, [p.var("i")]), weights, p.view(ys, [p.var("i")])), {"callee": "stage", "n_in": 2, "n_out": 1}, dtype=dtypes.float64
  )
  loop = _exit_loop(_range("i", 4), [call])
  root = _proc("root", [xs, weights, ys], [loop], input_count=2)
  return p.program([stage, root]), loop
