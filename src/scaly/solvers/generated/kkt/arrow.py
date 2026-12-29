"""Block-tridiagonal arrow structure detection (adapted from PIQP 0.7.0 ``MultistageKKT::extract_arrow_structure``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ....ir.expr import Expr
from . import KKTMatrices
from .block_structure import BlockInfo, BlockStructureInfo, FlopCounts
from .sparse import rows_cols


def extract_arrow_structure(data: KKTMatrices | Any) -> tuple[BlockInfo, ...]:
  """Find the block-tridiagonal + arrow blocks of the condensed KKT matrix from its sparsity pattern."""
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

    if at_end and current_block_info.diag_block_size > 0:
      assert current_block_info.off_diag_block_size == 0
      block_info.append(BlockInfo(current_block_info.diag_block_start, current_block_info.diag_block_size, current_block_info.off_diag_block_size))
      _start_next_block(current_block_info)

    if at_end:
      break

  i = 0
  while i < len(block_info) - 1:
    if block_info[i].off_diag_size == block_info[i + 1].diag_size and block_info[i + 1].off_diag_size == 0:
      block_info[i] = BlockInfo(block_info[i].start, block_info[i].diag_size + block_info[i].off_diag_size, 0)
      del block_info[i + 1]
    i += 1

  block_info.append(BlockInfo(current_block_info.diag_block_start, current_block_info.arrow_width, 0))
  assert len(block_info) >= 2
  return tuple(block_info)


def condensed_kkt_structure(data: KKTMatrices | Any) -> list[np.ndarray]:
  from scipy import sparse

  n = data.P_utri.shape[0]

  def pattern(M: Expr | None) -> Any:
    assert M is not None
    rows, cols = rows_cols(M)
    return sparse.csr_array((np.ones(len(rows)), (rows, cols)), shape=(M.shape[0], M.shape[1]))

  AT, GT = pattern(data.AT), pattern(data.GT)
  C = sparse.triu(pattern(data.P_utri) + sparse.eye_array(n) + AT @ AT.T + GT @ GT.T, format="csr")
  C.sort_indices()
  return [C.indices[C.indptr[i] : C.indptr[i + 1]] for i in range(n)]


def get_next_block_structure(C: list[np.ndarray], row: int, current_info: BlockStructureInfo, flops: FlopCounts) -> BlockStructureInfo:
  n = len(C)
  next_info = replace(current_info)

  for col in C[row]:
    if col < next_info.diag_block_start or col + next_info.arrow_width >= n:
      continue

    current_block_size = next_info.diag_block_size + next_info.off_diag_block_size
    new_block_size = max(int(col) - next_info.diag_block_start + 1, current_block_size)
    max_diag_block_size = row - next_info.diag_block_start + 1
    new_min_diag_block_size = max(next_info.diag_block_size, (new_block_size + 1) // 2)
    new_diag_block_size = max(new_min_diag_block_size, max_diag_block_size)
    new_off_diag_block_size = new_block_size - new_diag_block_size
    remaining_width = n - next_info.diag_block_start - next_info.diag_block_size - next_info.off_diag_block_size
    new_arrow_width = min(max(next_info.arrow_width, n - int(col)), remaining_width)

    flops_tridiag_new = flops.tridiag
    flops_tridiag_new += flops_syrk(new_diag_block_size, next_info.prev_diag_block_size)
    flops_tridiag_new += flops_potrf(new_diag_block_size)
    flops_tridiag_new += flops_trsm(new_diag_block_size, new_off_diag_block_size)

    arrow_width_flops = (next_info.arrow_width + 3) // 4 * 4
    new_arrow_width_flops = (new_arrow_width + 3) // 4 * 4
    flops_arrow = (
      arrow_width_flops * flops.arrow_normalized_no_syrk
      + arrow_width_flops * arrow_width_flops * flops.arrow_normalized_syrk
      + flops_potrf(arrow_width_flops)
    )
    flops_arrow_new = (
      new_arrow_width_flops * flops.arrow_normalized_no_syrk + new_arrow_width_flops * new_arrow_width_flops * flops.arrow_normalized_syrk
    )
    flops_arrow_new += flops_gemm(new_arrow_width_flops, next_info.prev_diag_block_size, new_diag_block_size)
    flops_arrow_new += flops_trsm(new_diag_block_size, new_arrow_width_flops)
    flops_arrow_new += flops_syrk(new_arrow_width_flops, new_diag_block_size)
    flops_arrow_new += flops_potrf(new_arrow_width_flops)

    if usize_difference(flops_tridiag_new, flops.tridiag) <= usize_difference(flops_arrow_new, flops_arrow):
      next_info.diag_block_size = new_diag_block_size
      next_info.off_diag_block_size = new_off_diag_block_size
    else:
      next_info.arrow_width = new_arrow_width

  return next_info


def next_block_grows(C: list[np.ndarray], row: int, current_info: BlockStructureInfo, flops: FlopCounts) -> bool:
  if row + 1 >= len(C):
    return False
  next_info = get_next_block_structure(C, row + 1, current_info, flops)
  return next_info.diag_block_size + next_info.off_diag_block_size > current_info.diag_block_size + current_info.off_diag_block_size


def _start_next_block(info: BlockStructureInfo) -> None:
  info.diag_block_start += info.diag_block_size
  info.prev_diag_block_size = info.diag_block_size
  info.diag_block_size = info.off_diag_block_size
  info.off_diag_block_size = 0


def flops_gemm(m: int, n: int, k: int) -> int:
  return 2 * m * n * k


def flops_trsm(m: int, n: int) -> int:
  return m * m * n


def flops_syrk(n: int, k: int) -> int:
  return n * n * k


def flops_potrf(n: int) -> int:
  return n * n * n // 3


def usize_difference(a: int, b: int) -> int:
  return (a - b) % (1 << 64)


def _add_block_flops(flops: FlopCounts, info: BlockStructureInfo) -> None:
  flops.tridiag += flops_syrk(info.diag_block_size, info.prev_diag_block_size + 1)
  flops.tridiag += flops_potrf(info.diag_block_size)
  flops.tridiag += flops_trsm(info.diag_block_size, info.off_diag_block_size)
  flops.arrow_normalized_no_syrk += flops_gemm(1, info.prev_diag_block_size, info.diag_block_size)
  flops.arrow_normalized_no_syrk += flops_trsm(info.diag_block_size, 1)
  flops.arrow_normalized_syrk += flops_syrk(1, info.diag_block_size)
