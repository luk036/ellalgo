"""
LMI (Linear Matrix Inequality) feasibility oracle.

The `LMIOracle` class implements a feasibility oracle for LMI constraints
of the form:

    B - (F₁x₁ + F₂x₂ + ... + Fₙxₙ) ⪰ 0

where B and Fᵢ are symmetric matrices. It builds the matrix with a single
vectorized contraction and uses LDL^T factorization to check
positive semidefiniteness.

When a point is infeasible, the oracle returns a separating hyperplane (cut)
derived from the LDL^T witness vector, enabling the cutting-plane algorithm
to narrow the search space.
"""

from typing import List, Optional, Tuple

import numpy as np

from ellalgo.ell_typing import OracleFeas
from ellalgo.oracles.ldlt_mgr import LDLTMgr
from ellalgo.oracles.lmi_oracle_base import LMIBase

Cut = Tuple[np.ndarray, float]


class LMIOracle(LMIBase, OracleFeas):
    """
    Oracle for Linear Matrix Inequality (LMI) constraints.

    This class implements the `OracleFeas` interface for solving semidefinite
    feasibility problems involving Linear Matrix Inequalities (LMIs). An LMI
    constraint is of the form:

        B - (F₁x₁ + F₂x₂ + ... + Fₙxₙ) ⪰ 0

    where `B` and `Fᵢ` are symmetric matrices, and `x` is the vector of decision
    variables. The notation `⪰ 0` means that the resulting matrix is required to
    be positive semidefinite.

    The `assess_feas` method checks if a given solution `x` satisfies the LMI
    constraint. If it does, the method returns `None`. If not, it returns a
    separating hyperplane (a "cut") that separates the infeasible point from
    the feasible set.

    Concrete LMI oracle: assembles ``A(x) = B - Σ_k F_k x_k`` with one
    ``tensordot`` call and a positive ``sym_quad`` sign.
    """

    mat_f: List[np.ndarray]
    mat_f0: np.ndarray  # Constant term matrix in LMI
    ldlt_mgr: LDLTMgr
    _f_stack: Optional[np.ndarray]

    def __init__(self, mat_f: List[np.ndarray], mat_b: np.ndarray):
        """Initialize LMI Oracle with problem matrices.

        The constructor sets up the LMI constraint structure:
        (B - F₁x₁ - F₂x₂ - ... - Fₙxₙ) ⪰ 0

        :param mat_f: List of coefficient matrices [F₁, F₂, ..., Fₙ] where each F_i ∈ ℝ^{m×m}
        :param mat_b: Constant matrix B ∈ ℝ^{m×m} defining the LMI constraint
        """
        self.mat_f = mat_f  # Coefficient matrices for variables
        self.mat_f0 = mat_b  # Constant term matrix in LMI
        self.ldlt_mgr = LDLTMgr(
            len(mat_b)
        )  # Factorization manager for LDLT decomposition
        # Pre-stack coefficient matrices once so each assessment is one gemv.
        self._f_stack = np.stack(mat_f) if mat_f else None

    def assess_feas(self, xc: np.ndarray) -> Optional[Cut]:
        """
        Assess the feasibility of a candidate solution `xc`.

        This method checks if the given solution `xc` satisfies the LMI
        constraint. It does this by constructing the matrix `M(xc)` and
        performing an LDLT factorization to determine if it is positive
        semidefinite.

        Args:
            xc (np.ndarray): The candidate solution vector.

        Returns:
            Optional[Cut]: `None` if `xc` is feasible (i.e., the LMI constraint
            is satisfied). Otherwise, a tuple `(g, ep)` representing a
            separating hyperplane, where `g` is the subgradient and `ep` is
            the measure of violation.
        """

        if self._f_stack is None:
            mat = self.mat_f0.copy()
        else:
            mat = self.mat_f0 - np.tensordot(xc, self._f_stack, axes=1)
        return self._assess_matrix(mat, +1)
