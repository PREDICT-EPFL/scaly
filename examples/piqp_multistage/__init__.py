"""PIQP 0.7.0's multistage KKT system generated with Scaly, for ``piqp_sparse`` and ``piqp_dense`` alike.

``multistage_kkt`` finds the structure of ``Psi`` from its pattern alone, as PIQP's
``sparse/multistage_kkt.hpp`` does: the arrow, the blocks, the symbolic pattern of ``L`` and where
the stages differ or can share a kernel. ``stages`` factors and solves ``Psi`` by stages on dense
blocks, and ``backends`` gives both solvers that factorization, ``SparseMultistageSolver`` and
``DenseMultistageSolver``. ``problems`` builds random multistage QPs and ``plot_arrow_structure``
draws the structure on ``Psi`` and on its factor.
"""

from .multistage_kkt import DENSE_BLOCKS, Block, BlockCost, BlockInfo, BlockKernel, MultistageKKT, StageChange, StageKernels, StageRun, extract_arrow_structure

__all__ = ["DENSE_BLOCKS", "Block", "BlockCost", "BlockInfo", "BlockKernel", "MultistageKKT", "StageChange", "StageKernels", "StageRun", "extract_arrow_structure"]
