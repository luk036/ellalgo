"""
LDL^T factorization manager for symmetric matrices.

The `LDLTMgr` class implements a square-root-free Cholesky decomposition
(A = LDL^T) for symmetric matrices. Key features:

    - Lazy evaluation: Accepts a callback for element access, avoiding full
      matrix construction. Useful for large or implicitly-defined matrices.
    - Positive definiteness check via diagonal entry monitoring.
    - Witness vector computation for non-SPD matrices, certifying infeasibility.
    - Quadratic form computation using the witness vector.
    - Square root (Cholesky factor) extraction for SPD matrices.

This is primarily used by LMI (Linear Matrix Inequality) oracles to check
positive semidefiniteness during cutting-plane iterations.
"""

import math
from typing import Callable, Tuple

import numpy as np


class LDLTMgr:
    """
    The `LDLTMgr` class implements a square-root-free version of the Cholesky
    decomposition, known as LDLT factorization. This method decomposes a symmetric
    matrix A into A = LDL^T, where L is a lower triangular matrix with ones on
    the diagonal, D is a diagonal matrix, and L^T is the transpose of L.

    This factorization is particularly useful for Linear Matrix Inequality (LMI)
    oracles in optimization problems. Its main advantages include:

    - **Numerical Stability**: By avoiding the computation of square roots, the
      LDLT factorization can be more numerically stable than the standard
      Cholesky decomposition.
    - **Efficiency**: The square-root-free nature of the algorithm can also lead
      to performance improvements.
    - **Lazy Evaluation**: The implementation supports lazy evaluation, allowing
      it to work with matrices that are not explicitly stored in memory.

    The class provides the following capabilities:

    - Check if a matrix is symmetric positive-definite (SPD).
    - Find a "witness" vector that certifies that a matrix is not SPD.
    - Compute the Cholesky factorization (R matrix such that A = R^T R) if the
      matrix is SPD.
    """

    __slots__ = ("pos", "wit", "_ndim", "_storage")

    def __init__(self, ndim: int):
        """
        Initializes the LDLT manager with given matrix dimension.

        Args:
            ndim: The dimension of the square matrix to be factorized.

        The initialization prepares all necessary storage to avoid repeated allocations
        during factorization, including position tracking, witness vector storage,
        and the factorization storage matrix.
        """
        self.pos: Tuple[int, int] = (0, 0)
        self.wit: np.ndarray = np.zeros(ndim)
        self._ndim: int = ndim
        self._storage: np.ndarray = np.zeros((ndim, ndim))  # pre-allocate storage

    def factorize(self, mat: np.ndarray) -> bool:
        """
        Performs LDLT factorization on a NumPy array.

        The array is copied so the caller's matrix is not overwritten.

        Args:
            mat (np.ndarray): The symmetric matrix to be factorized.

        Returns:
            bool: `True` if the matrix is positive-definite, `False` otherwise.

        Examples:
            >>> mat = np.array([[1.0, 0.5, 0.5], [0.5, 1.25, 0.75], [0.5, 0.75, 1.5]])
            >>> ldl = LDLTMgr(3)
            >>> ldl.factorize(mat)
            True
        """
        return self._factor_dense(mat, allow_semidefinite=False)

    def _factor_dense(self, mat: np.ndarray, allow_semidefinite: bool) -> bool:
        """Dense, column-wise LDL^T factorization with rank-1 trailing updates.

        The factorization sweeps column by column; each step divides one
        column by its pivot and applies a vectorized rank-1 update to the
        trailing submatrix (the Schur complement). Pivot policy matches the
        legacy lazy sweep: a negative pivot always fails, while a zero pivot
        either fails (``allow_semidefinite=False``) or restarts the sweep on
        the untouched trailing submatrix (``allow_semidefinite=True``).

        Args:
            mat: Symmetric matrix to factorize.
            allow_semidefinite: Whether zero pivots are accepted.

        Returns:
            bool: True if the matrix is (semi)definite per the policy.
        """
        n = self._ndim
        a = np.array(mat, dtype=float, copy=True)
        if a.shape != (n, n):
            raise ValueError(f"Expected a {n}x{n} matrix, got {a.shape}")
        orig = a.copy()
        self._storage.fill(0.0)
        self.pos = (0, 0)
        start = 0
        for j in range(n):
            diag = a[j, j]
            if diag < 0.0:
                self._storage[j, j] = diag
                self.pos = (start, j + 1)
                return False
            if diag == 0.0:
                self._storage[j, j] = 0.0
                if not allow_semidefinite:
                    self.pos = (start, j + 1)
                    return False
                start = j + 1  # restart on the raw trailing submatrix
                if start < n:
                    a[start:, start:] = orig[start:, start:]
                continue
            self._storage[j, j] = diag
            if j + 1 < n:
                col = a[j + 1 :, j] / diag
                self._storage[j + 1 :, j] = col
                # Rank-1 update of the trailing Schur complement.
                a[j + 1 :, j + 1 :] -= np.outer(col, a[j + 1 :, j])
        return self.is_spd()

    def _factor_impl(
        self,
        get_elem: Callable[[int, int], float],
        allow_semidefinite: bool,
    ) -> bool:
        """Factorize a symmetric matrix supplied through a lazy element accessor.

        The lower triangle is materialized once (the matrix is symmetric),
        then handed to the dense, column-wise :meth:`_factor_dense` kernel.

        Args:
            get_elem: Function that returns matrix element at (i,j) position.
            allow_semidefinite: If True, zero pivots advance the start index
                instead of stopping the factorization.

        Returns:
            bool: True if the matrix is (semi)definite per the policy.
        """
        n = self._ndim
        mat = np.empty((n, n), dtype=float)
        for i in range(n):
            for j in range(i + 1):
                value = get_elem(i, j)
                mat[i, j] = value
                mat[j, i] = value
        return self._factor_dense(mat, allow_semidefinite)

    def factor(self, get_elem: Callable[[int, int], float]) -> bool:
        """
        Performs LDLT factorization using lazy element access.

        The factorization proceeds row by row, computing diagonal entries and off-diagonal
        multipliers. If any diagonal entry becomes non-positive, factorization stops early
        and records the failure position.

        Args:
            get_elem: Function that returns matrix element at (i,j) position

        Returns:
            bool: True if matrix is positive definite (all diagonal entries positive)

        The factorization stores results in _storage:
        - Diagonal entries (D matrix) are stored in _storage[i,i]
        - Off-diagonal entries (L matrix) are stored in _storage[i,j] for j < i

        Examples:
            >>> mat = np.array([[1.0, 0.5, 0.5], [0.5, 1.25, 0.75], [0.5, 0.75, 1.5]])
            >>> ldl = LDLTMgr(3)
            >>> ldl.factor(lambda i, j: mat[i, j])
            True
        """
        return self._factor_impl(get_elem, allow_semidefinite=False)

    def factor_with_allow_semidefinite(
        self, get_elem: Callable[[int, int], float]
    ) -> bool:
        """
        Performs LDLT factorization allowing for positive semi-definite matrices.

        Similar to factor() but handles zero diagonal entries (indicating semi-definiteness)
        by restarting factorization from the next row.

        Args:
            get_elem: Function that returns matrix element at (i,j) position

        Returns:
            bool: True if matrix is positive semi-definite (no negative diagonal entries)

        This version is more tolerant of zero diagonal entries than factor(), which
        requires strictly positive entries for positive definiteness.

        Examples:
            >>> mat = np.array([[1.0, 0.5, 0.5], [0.5, 1.25, 0.75], [0.5, 0.75, 1.5]])
            >>> ldl = LDLTMgr(3)
            >>> ldl.factor_with_allow_semidefinite(lambda i, j: mat[i, j])
            True
        """
        return self._factor_impl(get_elem, allow_semidefinite=True)

    def is_spd(self) -> bool:
        """
        Checks if the matrix is symmetric positive definite (SPD).

        Returns:
            bool: True if the matrix is SPD (pos[1] == 0), False otherwise

        The check is based on whether any diagonal entry was non-positive during
        factorization, which would have set pos[1] to a non-zero value.

        Examples:
            >>> mat = np.array([[1.0, 0.5, 0.5], [0.5, 1.25, 0.75], [0.5, 0.75, 1.5]])
            >>> ldl = LDLTMgr(3)
            >>> ldl.factorize(mat)
            True
            >>> ldl.is_spd()
            True
        """
        return self.pos[1] == 0

    def witness(self) -> float:
        """
        Computes a witness vector proving the matrix is not positive definite.

        Returns:
            float: The negative eigenvalue (ep) showing v^T A v = -ep < 0

        Raises:
            AssertionError: If called on a positive definite matrix

        The witness vector is stored in self.wit and can be accessed after calling
        this method. The vector satisfies v^T A v < 0 for the failed submatrix.

        Examples:
            >>> mat = np.array([[1.0, 2.0, 3.0], [2.0, 3.5, 5.0], [3.0, 5.0, 6.0]])
            >>> ldl = LDLTMgr(3)
            >>> ldl.factorize(mat)
            False
            >>> ldl.witness()
            np.float64(0.5)
        """
        if self.is_spd():
            raise AssertionError()
        start, pos = self.pos
        m = pos - 1
        self.wit[m] = 1.0
        for i in range(m, start, -1):
            self.wit[i - 1] = -self._storage[i:pos, i - 1].dot(self.wit[i:pos])
        return -self._storage[m, m]

    def sym_quad(self, mat: np.ndarray) -> float:
        """
        Computes the quadratic form v^T M v using the witness vector.

        Args:
            mat: The matrix M to compute the quadratic form with

        Returns:
            float: The value of v^T M v where v is the witness vector

        Note: witness() must be called first to set up the witness vector.
        The computation uses only the submatrix where positive definiteness failed.

        Examples:
            >>> mat = np.array([[1.0, 2.0, 3.0], [2.0, 3.5, 5.0], [3.0, 5.0, 6.0]])
            >>> ldl = LDLTMgr(3)
            >>> ldl.factorize(mat)
            False
            >>> ldl.pos
            (0, 2)
            >>> ldl.witness() # call this before sym_quad()
            np.float64(0.5)
            >>> ldl.wit
            array([-2.,  1.,  0.])
            >>> mat_b = np.array([[1.0, 0.5, 0.5], [0.5, 1.25, 0.75], [0.5, 0.75, 1.5]])
            >>> ldl.sym_quad(mat_b)
            np.float64(3.25)
        """
        start, ndim = self.pos
        wit = self.wit[start:ndim]
        return wit.dot(mat[start:ndim, start:ndim] @ wit)

    def sqrt(self) -> np.ndarray:
        """
        Computes the upper triangular square root matrix R where A = R^T R.

        Returns:
            np.ndarray: Upper triangular matrix R

        Raises:
            AssertionError: If matrix is not positive definite

        This is essentially the Cholesky decomposition, computed from the LDLT
        factors without directly computing square roots until the final step.

        Examples:
            >>> mat = np.array([[1.0, 0.5, 0.5], [0.5, 1.25, 0.75], [0.5, 0.75, 1.5]])
            >>> ldl = LDLTMgr(3)
            >>> ldl.factorize(mat)
            True
            >>> ldl.sqrt()
            array([[1. , 0.5, 0.5],
                   [0. , 1. , 0.5],
                   [0. , 0. , 1. ]])
        """
        if not self.is_spd():
            raise AssertionError()
        R = np.zeros((self._ndim, self._ndim))
        for i in range(self._ndim):
            R[i, i] = math.sqrt(self._storage[i, i])
            for j in range(i + 1, self._ndim):
                R[i, j] = self._storage[j, i] * R[i, i]
        return R
