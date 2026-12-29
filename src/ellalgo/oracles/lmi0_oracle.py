"""
LMI oracle with zero constant term.

This module provides a feasibility oracle for Linear Matrix Inequality (LMI)
constraints of the form F(x) = Σ x_k F_k ⪰ 0, where the constant matrix B
is zero. It uses LDL^T factorization to check positive semidefiniteness and
returns separating hyperplanes for infeasible points.
"""

from typing import List, Optional, Tuple

import numpy as np

from ellalgo.ell_typing import OracleFeas
from ellalgo.oracles.ldlt_mgr import LDLTMgr
from ellalgo.oracles.lmi_oracle_base import LMIBase

Cut = Tuple[np.ndarray, float]


class LMI0Oracle(LMIBase, OracleFeas):
    """
    Oracle for the Linear Matrix Inequality (LMI) constraint: F(x) ⪰ 0.

    This class is a specialized oracle for solving the LMI feasibility problem
    where the constant matrix `B` is zero. The constraint is of the form:

        F(x) = F₁x₁ + F₂x₂ + ... + Fₙxₙ ⪰ 0

    where `Fᵢ` are symmetric matrices and `x` is the vector of decision
    variables.

    The `assess_feas` method checks if a given solution `x` satisfies the LMI
    constraint. If it does, the method returns `None`. If not, it returns a
    separating hyperplane (a "cut") that separates the infeasible point from
    the feasible set.

    Concrete LMI oracle: assembles ``A(x) = Σ_k F_k x_k`` with one
    ``tensordot`` call and a negative ``sym_quad`` sign.
    """

    mat_f: List[np.ndarray]
    ldlt_mgr: LDLTMgr
    _f_stack: np.ndarray

    def __init__(self, mat_f: List[np.ndarray]):
        """Initialize LMI oracle with coefficient matrices.

        Args:
            mat_f: List of symmetric coefficient matrices [F₁, F₂, ..., Fₙ].
                Each F_k must be a square matrix of the same dimension.
                mat_f[0] determines the matrix size m×m.
        """
        self.mat_f = mat_f  # Store coefficient matrices
        # Initialize LDLT factorization manager with matrix dimension from F₁
        self.ldlt_mgr = LDLTMgr(len(mat_f[0]))
        self._f_stack = np.stack(mat_f)

    def assess_feas(self, x: np.ndarray) -> Optional[Cut]:
        """
        Assess the feasibility of a candidate solution `x`.

        This method checks if the given solution `x` satisfies the LMI
        constraint `F(x) ⪰ 0`. It does this by constructing the matrix `F(x)`
        and performing an LDLT factorization to determine if it is positive
        semidefinite.

        Args:
            x (np.ndarray): The candidate solution vector.

        Returns:
            Optional[Cut]: `None` if `x` is feasible (i.e., the LMI constraint
            is satisfied). Otherwise, a tuple `(g, ep)` representing a
            separating hyperplane, where `g` is the subgradient and `ep` is
            the measure of violation.
        """

        mat = np.tensordot(x, self._f_stack, axes=1)
        return self._assess_matrix(mat, -1)
