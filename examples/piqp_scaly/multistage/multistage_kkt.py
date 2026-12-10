"""PIQP 0.7.0's ``MultistageKKT::extract_arrow_structure`` (``sparse/multistage_kkt.tpp``): the blocks of the condensed KKT matrix, found from its pattern when the solver is generated.

In the given order of the variables, the condensed KKT matrix of a problem written stage after
stage is block tridiagonal, with an arrow: the variables coupled to every stage collect in a dense
border at the end.

    [D_1                                  ]
    [B_1 D_2                              ]
    [    B_2 D_3                          ]
    [            ...                      ]
    [                      B_N-2 D_N-1    ]
    [E_1 E_2 E_3 ... E_N-3 E_N-2 E_N-1 D_N]

Row by row, each entry right of the current diagonal block either grows that block or widens the
arrow so that the entry falls in the border, whichever adds fewer flops to the factorization of the
dense blocks. A Cholesky factor in this order keeps the structure: its fill stays inside the blocks.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import sparse

import scaly as sc

from ..data import Problem
from ..sparse.utils import rows_cols
from .block_structure import BlockInfo, BlockStructureInfo, FlopCounts


def extract_arrow_structure(data: Problem) -> tuple[BlockInfo, ...]:
  """PIQP's ``extract_arrow_structure``: the blocks of the condensed KKT matrix, the last one the corner of the arrow.

  A block is closed once its diagonal part is at least twice its coupling to the next block, once
  the next row would grow it, or at the arrow. Blocks split in two are then merged, which saves
  kernel calls and no flops.
  """
  C = condensed_kkt_structure(data)
  n = len(C)
  block_info: list[BlockInfo] = []
  current_block_info = BlockStructureInfo()
  flops = FlopCounts()

  for i in range(n):
    current_block_info = get_next_block_structure(C, i, current_block_info, flops)

    if i + 1 < current_block_info.diag_block_start + current_block_info.diag_block_size:
      continue

    hit_optimal_ratio = current_block_info.diag_block_size >= 2 * current_block_info.off_diag_block_size
    at_end = i + 1 >= n - current_block_info.arrow_width

    if hit_optimal_ratio or at_end or next_block_grows(C, i, current_block_info, flops):
      block_info.append(BlockInfo(current_block_info.diag_block_start, current_block_info.diag_block_size, current_block_info.off_diag_block_size))
      _add_block_flops(flops, current_block_info)
      _start_next_block(current_block_info)

    # finalize the last block before the arrow if it exists
    if at_end and current_block_info.diag_block_size > 0:
      assert current_block_info.off_diag_block_size == 0
      block_info.append(BlockInfo(current_block_info.diag_block_start, current_block_info.diag_block_size, current_block_info.off_diag_block_size))
      _start_next_block(current_block_info)

    if at_end:
      break

  # merge blocks which are split in two. As PIQP's loop does, the index steps past a merged block.
  i = 0
  while i < len(block_info) - 1:
    if block_info[i].off_diag_size == block_info[i + 1].diag_size and block_info[i + 1].off_diag_size == 0:
      block_info[i] = BlockInfo(block_info[i].start, block_info[i].diag_size + block_info[i].off_diag_size, 0)
      del block_info[i + 1]
    i += 1

  # last block corresponds to corner block of arrow
  block_info.append(BlockInfo(current_block_info.diag_block_start, current_block_info.arrow_width, 0))
  assert len(block_info) >= 2
  return tuple(block_info)


def condensed_kkt_structure(data: Problem) -> list[np.ndarray]:
  """The pattern of ``C = P_ltri + I + tril(AT A) + tril(GT G)``, PIQP's condensed KKT structure for the analysis.

  PIQP walks ``C``'s lower triangle column by column, which visits row ``i`` of the upper triangle
  from left to right. So entry ``i`` of the list holds the columns ``j >= i`` stored in row ``i`` of
  the upper triangle, in increasing order. Only the patterns are read: every stored entry counts,
  whatever its value.
  """
  n = data.n

  def pattern(M: sc.Expr | None) -> sparse.csr_array:
    assert M is not None
    rows, cols = rows_cols(M)
    return sparse.csr_array((np.ones(len(rows)), (rows, cols)), shape=(M.shape[0], M.shape[1]))

  AT, GT = pattern(data.AT), pattern(data.GT)
  C = sparse.triu(pattern(data.P_utri) + sparse.eye_array(n) + AT @ AT.T + GT @ GT.T, format="csr")
  C.sort_indices()
  return [C.indices[C.indptr[i] : C.indptr[i + 1]] for i in range(n)]


def get_next_block_structure(C: list[np.ndarray], row: int, current_info: BlockStructureInfo, flops: FlopCounts) -> BlockStructureInfo:
  """PIQP's ``get_next_block_structure``: the block structure once every entry of ``row`` is placed.

  Each entry right of the current diagonal block and left of the arrow either grows the block or
  widens the arrow to take it, whichever adds fewer flops to those of the blocks already closed.
  """
  n = len(C)
  next_info = replace(current_info)

  for col in C[row]:
    if col < next_info.diag_block_start or col + next_info.arrow_width >= n:
      continue

    # current block size
    current_block_size = next_info.diag_block_size + next_info.off_diag_block_size
    # calculate new block size
    new_block_size = max(int(col) - next_info.diag_block_start + 1, current_block_size)
    # diag block is limited to current block height
    max_diag_block_size = row - next_info.diag_block_start + 1
    # min diagonal block must be at least half the block size, rounded up
    new_min_diag_block_size = max(next_info.diag_block_size, (new_block_size + 1) // 2)
    # split block size to have the highest diag block
    new_diag_block_size = max(new_min_diag_block_size, max_diag_block_size)
    new_off_diag_block_size = new_block_size - new_diag_block_size
    # potential new arrow width
    remaining_width = n - next_info.diag_block_start - next_info.diag_block_size - next_info.off_diag_block_size
    new_arrow_width = min(max(next_info.arrow_width, n - int(col)), remaining_width)

    flops_tridiag_new = flops.tridiag
    # L_i = chol(D_i - C_{i-1} * C_{i-1}^T)
    flops_tridiag_new += flops_syrk(new_diag_block_size, next_info.prev_diag_block_size)
    flops_tridiag_new += flops_potrf(new_diag_block_size)
    # C_i = B_i * L_i^{-T}
    flops_tridiag_new += flops_trsm(new_diag_block_size, new_off_diag_block_size)

    # the dense kernels use blocks at least 4 wide, so the arrow is counted in multiples of 4
    arrow_width_flops = (next_info.arrow_width + 3) // 4 * 4
    new_arrow_width_flops = (new_arrow_width + 3) // 4 * 4
    # current arrow flop count from the normalized counts
    flops_arrow = (
      arrow_width_flops * flops.arrow_normalized_no_syrk
      + arrow_width_flops * arrow_width_flops * flops.arrow_normalized_syrk
      + flops_potrf(arrow_width_flops)
    )
    # new arrow flop count from the normalized counts
    flops_arrow_new = (
      new_arrow_width_flops * flops.arrow_normalized_no_syrk + new_arrow_width_flops * new_arrow_width_flops * flops.arrow_normalized_syrk
    )
    # F_i = (E_i - F_{i-1} * C_{i-1}^T) * L_i^{-T}
    flops_arrow_new += flops_gemm(new_arrow_width_flops, next_info.prev_diag_block_size, new_diag_block_size)
    flops_arrow_new += flops_trsm(new_diag_block_size, new_arrow_width_flops)
    # L_N = chol(D_N - sum F_i * F_i^T)
    flops_arrow_new += flops_syrk(new_arrow_width_flops, new_diag_block_size)
    flops_arrow_new += flops_potrf(new_arrow_width_flops)

    # accept the new diagonal block size, or assign the entry to the arrow
    if usize_difference(flops_tridiag_new, flops.tridiag) <= usize_difference(flops_arrow_new, flops_arrow):
      next_info.diag_block_size = new_diag_block_size
      next_info.off_diag_block_size = new_off_diag_block_size
    else:
      next_info.arrow_width = new_arrow_width

  return next_info


def next_block_grows(C: list[np.ndarray], row: int, current_info: BlockStructureInfo, flops: FlopCounts) -> bool:
  """PIQP's ``next_block_grows``: whether placing the entries of ``row + 1`` would make the current block larger."""
  if row + 1 >= len(C):
    return False
  next_info = get_next_block_structure(C, row + 1, current_info, flops)
  return next_info.diag_block_size + next_info.off_diag_block_size > current_info.diag_block_size + current_info.off_diag_block_size


def _start_next_block(info: BlockStructureInfo) -> None:
  """Move ``info`` past the block just closed: its coupling to the next block becomes that block's diagonal part."""
  info.diag_block_start += info.diag_block_size
  info.prev_diag_block_size = info.diag_block_size
  info.diag_block_size = info.off_diag_block_size
  info.off_diag_block_size = 0


# The flops of the dense block operations.


def flops_gemm(m: int, n: int, k: int) -> int:
  """``A * B``, ``A`` in ``R^{m x k}``, ``B`` in ``R^{k x n}``."""
  return 2 * m * n * k


def flops_trsm(m: int, n: int) -> int:
  """``A^-1 * B``, ``A`` in ``R^{m x m}`` triangular, ``B`` in ``R^{m x n}``."""
  return m * m * n


def flops_syrk(n: int, k: int) -> int:
  """``C + A * A^T``, ``C`` in ``R^{n x n}`` triangular, ``A`` in ``R^{n x k}``."""
  return n * n * k


def flops_potrf(n: int) -> int:
  """``chol(A)``, ``A`` in ``R^{n x n}``."""
  return n * n * n // 3


def usize_difference(a: int, b: int) -> int:
  """``a - b`` as PIQP computes it on ``usize``, an unsigned 64-bit integer: a negative difference wraps around to a large one."""
  return (a - b) % (1 << 64)


def _add_block_flops(flops: FlopCounts, info: BlockStructureInfo) -> None:
  """Add the flops of the block ``info`` closes to ``flops``."""
  # L_i = chol(D_i - C_{i-1} * C_{i-1}^T)
  flops.tridiag += flops_syrk(info.diag_block_size, info.prev_diag_block_size + 1)
  flops.tridiag += flops_potrf(info.diag_block_size)
  # C_i = B_i * L_i^{-T}
  flops.tridiag += flops_trsm(info.diag_block_size, info.off_diag_block_size)
  # F_i = (E_i - F_{i-1} * C_{i-1}^T) * L_i^{-T}
  flops.arrow_normalized_no_syrk += flops_gemm(1, info.prev_diag_block_size, info.diag_block_size)
  flops.arrow_normalized_no_syrk += flops_trsm(info.diag_block_size, 1)
  # L_N = chol(D_N - sum F_i * F_i^T)
  flops.arrow_normalized_syrk += flops_syrk(1, info.diag_block_size)
