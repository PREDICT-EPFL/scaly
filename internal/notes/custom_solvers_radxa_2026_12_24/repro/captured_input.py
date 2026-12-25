"""A nested Function that uses a value of its enclosing Function: an error when the names differ, a wrong result when they match."""
import numpy as np, scaly as sc


@sc.function(bare=True)
def bare(a, b):
  return sc.function(bare=True)(lambda v: v + a)(b)


@sc.function
def annotated(x: sc.Vector2d, y: sc.Vector2d) -> sc.Vector2d:
  outer_x = x

  @sc.function
  def inner(x: sc.Vector2d) -> sc.Vector2d:
    return x + outer_x

  return inner(y)


def names_differ(x, y):
  @sc.function
  def outer(p: sc.Vector2d, q: sc.Vector2d) -> sc.Vector2d:
    @sc.function
    def inner(v: sc.Vector2d) -> sc.Vector2d:
      return v + p

    return inner(q)

  return outer(x, y)


x = np.array([1.0, 2.0])
for fun in (bare, annotated, names_differ):
  try:
    print(f"{fun.__name__ if hasattr(fun, '__name__') else fun.name:14s} {fun(x, 10 * x)}  expected {11 * x}")
  except ValueError as error:
    print(f"{fun.__name__:14s} ValueError: {error}")
