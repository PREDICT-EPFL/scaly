from typing import Annotated

import scaly as sc


@sc.function
def simple(x: sc.Vector2d, y: sc.Vector2d) -> sc.Tup[Annotated[sc.Vector2d, "y"], Annotated[sc.Vector2d, "z"]]:
  return sc.tup(y, 2 * x)
