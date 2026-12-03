"""
Cutting-plane algorithms for convex optimization.

This module implements the core cutting-plane loop that drives the ellipsoid
method. It provides four algorithm entry points:

    - cutting_plane_feas: Solve convex feasibility problems f(x) ≤ 0.
    - cutting_plane_optim: Solve convex maximization problems.
    - cutting_plane_optim_q: Variant for discrete/quantized optimization.
    - bsearch: Binary search over monotonic objectives using a feasibility oracle.

The algorithms work iteratively: at each step the oracle assesses the current
center point, returning either success (feasible/optimal) or a cutting plane
that eliminates part of the search space. The process repeats until convergence
or iteration limit.
"""

import copy
from typing import Any, Optional, Tuple

import numpy as np

from .ell_config import CutStatus, Options, SolverStatus
from .ell_typing import (
    ArrayType,
    Num,
    OracleBS,
    OracleFeas,
    OracleOptim,
    OracleOptimQ,
    SearchSpace,
)

_EPS = float(np.finfo(np.float64).eps)


def _stalled(tsq: float, tsq_prev: Optional[float]) -> bool:
    r"""Report whether ``tsq`` has stopped decreasing beyond float resolution.

    An absolute threshold on ``tsq`` (which scales with the problem data) can be
    unreachable once the search space shrinks to the representable limit; the
    quantity then stalls above the tolerance and the loop would spin to
    ``max_iters`` without refining anything. This companion test detects that
    stagnation, mirroring the bracket guard already used by :func:`bsearch`.

    Examples:
        >>> _stalled(1.0, None)
        False
        >>> _stalled(0.0, 1.0)
        False
        >>> _stalled(1.0, 1.0)
        True
        >>> _stalled(1.0, 0.5)
        False
    """
    if tsq_prev is None or tsq <= 0.0:
        return False
    return abs(tsq_prev - tsq) <= _EPS * tsq


def _apply_options(space: SearchSpace[ArrayType], options: Options) -> None:
    """Propagate the positive-definiteness check from ``Options`` to ``space``."""
    if hasattr(space, "check_pd"):
        space.check_pd = options.check_pd  # type: ignore[attr-defined]


def half_nonnegative(n: Num) -> Num:
    r"""Return :math:`\lfloor n/2 \rfloor` for a non-negative ``n``.

    Mirrors the C++/Rust ``half_nonnegative`` helper. For integers, unsigned
    (floor) division avoids overflow and the float-conversion drift of ``n / 2``;
    for floats it is ordinary division.

    Examples:
        >>> half_nonnegative(5)
        2
        >>> half_nonnegative(5.0)
        2.5
    """
    if isinstance(n, int) and not isinstance(n, bool):
        return n // 2
    return n / 2


class SolverResult(tuple):
    """Result of a cutting-plane / binary-search solve.

    Unpacks exactly like the historical plain tuples (``x, niter = ...``) while
    additionally exposing :attr:`status`, so callers can tell an exhausted
    search space (``Infeasible``) apart from an iteration-cap stop
    (``MaxIters``) — both previously surfaced only as ``None``.

    Examples:
        >>> result = SolverResult((1, 2), SolverStatus.Success)
        >>> x, niter = result
        >>> x, niter
        (1, 2)
        >>> result.status is SolverStatus.Success
        True
    """

    status: SolverStatus

    def __new__(cls, values: Tuple[Any, ...], status: SolverStatus) -> "SolverResult":
        result = super().__new__(cls, values)
        result.status = status
        return result


def cutting_plane_feas(
    omega: OracleFeas[ArrayType],
    space: SearchSpace[ArrayType],
    options: Optional[Options] = None,
) -> Tuple[Optional[ArrayType], int]:
    r"""Cutting-plane algorithm for convex feasibility problems.

    This algorithm solves the problem of finding a feasible solution for a convex
    function `f(x)` such that `f(x) <= 0`. It uses an iterative cutting-plane
    approach.

    Implementation Details:
    The algorithm works as follows:

    1. At each iteration, it queries the oracle at the current center point `xc`.
    2. If the point is feasible (i.e., `cut` is `None`), it returns `xc` as a
       solution.
    3. If the point is infeasible, the oracle returns a separating hyperplane
       (a "cut").
    4. The search space is then updated by eliminating the region that violates
       the cut.
    5. This process is repeated until the search space becomes too small (i.e.,
       `tsq < tolerance`).

    Mathematical Basis:
    For a convex function `f` and a given point `xc`, if `f(xc) > 0`, there
    exists a subgradient `g` such that `f(x) >= g^T(x - xc) + f(xc)` for all
    `x`. The cut is defined by `g^T(x - xc) + beta <= 0`, where `beta = f(xc)`.
    This cut eliminates the infeasible region from the search space.

    .. svgbob::
       :align: center

     ┌────────────┐    ┌───────────┐┌──────────┐
     │CuttingPlane│    │SearchSpace││OracleFeas│
     └─────┬──────┘    └─────┬─────┘└────┬─────┘
           │                 │           │
           │   request xc    │           │
           │────────────────>│           │
           │                 │           │
           │    return xc    │           │
           │<────────────────│           │
           │                 │           │
           │       assess_feas(xc)       │
           │────────────────────────────>│
           │                 │           │
           │         return cut          │
           │<────────────────────────────│
           │                 │           │
           │update by the cut│           │
           │────────────────>│           │
     ┌─────┴──────┐    ┌─────┴─────┐┌────┴─────┐
     │CuttingPlane│    │SearchSpace││OracleFeas│
     └────────────┘    └───────────┘└──────────┘

    Args:
        omega (ellalgo.ell_typing.OracleFeas): The feasibility oracle.
        space (ellalgo.ell_typing.SearchSpace): The search space.
        options (ellalgo.ell_config.Options, optional): The options for the algorithm. Defaults to
            `Options()`.

    Returns:
        Tuple[Optional[ArrayType], int]: A tuple containing the feasible solution
        (if found) and the number of iterations.

    Examples:
        >>> import numpy as np
        >>> from ellalgo.cutting_plane import cutting_plane_feas
        >>> from ellalgo.ell import Ell
        >>> from ellalgo.ell_config import Options
        >>> class MyOracle:
        ...     def assess_feas(self, xc):
        ...         return (np.array([1.0, 1.0]), 0.0) if xc[0] + xc[1] > 0 else None
        >>> omega = MyOracle()
        >>> space = Ell(10.0, np.array([0.0, 0.0]))
        >>> x, niter = cutting_plane_feas(omega, space, Options())
        >>> x is not None
        True
    """
    if options is None:
        options = Options()
    _apply_options(space, options)
    tsq_prev: Optional[float] = None
    for niter in range(options.max_iters):
        # Evaluate current solution
        cut = omega.assess_feas(space.xc())
        if cut is None:  # Found feasible point
            return SolverResult((space.xc(), niter), SolverStatus.Success)
        # Update search space with new constraint
        status = space.update_bias_cut(cut)
        if status == CutStatus.Unknown:  # Numerical breakdown
            return SolverResult((None, niter), SolverStatus.Failed)
        if status != CutStatus.Success:
            return SolverResult((None, niter), SolverStatus.Infeasible)
        tsq = space.tsq()
        if tsq < options.tolerance:
            return SolverResult((None, niter), SolverStatus.Infeasible)
        if options.stall_guard and _stalled(tsq, tsq_prev):
            return SolverResult((None, niter), SolverStatus.Stalled)
        tsq_prev = tsq
    return SolverResult((None, options.max_iters), SolverStatus.MaxIters)


def cutting_plane_optim(
    omega: OracleOptim[ArrayType],
    space: SearchSpace[ArrayType],
    gamma: float,
    options: Optional[Options] = None,
) -> Tuple[Optional[ArrayType], float, int]:
    """Cutting-plane method for convex optimization problems.

    This algorithm solves the problem of maximizing a variable `gamma` subject to
    the constraint `f(x) >= gamma`, where `f` is a convex function. It uses a
    cutting-plane approach with central and bias cut updates.

    The algorithm maintains the current best `gamma` and the corresponding
    candidate solution `x_best`. It alternates between two types of cuts:

    1. Optimality cuts: These are used to improve the value of `gamma` when a
       better solution is found.
    2. Feasibility cuts: These are used to maintain the feasibility of the solution
       space as `gamma` increases.

    The update rules for the search space are as follows:

    - Central cut: This tightens the search around a solution that has shown
      improvement.
    - Bias cut: This maintains the feasibility of the current `gamma` level.

    Args:
        omega (ellalgo.ell_typing.OracleOptim): The optimization oracle.
        space (ellalgo.ell_typing.SearchSpace): The search space.
        gamma (float): The initial best objective value.
        options (ellalgo.ell_config.Options, optional): The options for the algorithm. Defaults to
            `Options()`.

    Returns:
        Tuple[Optional[ArrayType], float, int]: A tuple containing the best
        solution, the achieved `gamma`, and the number of iterations.

    Examples:
        >>> import numpy as np
        >>> from ellalgo.cutting_plane import cutting_plane_optim
        >>> from ellalgo.ell import Ell
        >>> from ellalgo.ell_config import Options
        >>> class MyOracle:
        ...     def assess_optim(self, xc, gamma):
        ...         g = 2 * (xc[0] + xc[1]) * np.array([1.0, 1.0])
        ...         if np.all(g == 0.0):
        ...             g = np.array([1.0, 1.0])
        ...         if (xc[0] + xc[1])**2 > gamma:
        ...             return (g, 0.0), (xc[0] + xc[1])**2
        ...         else:
        ...             return (g, 0.0), None
        >>> omega = MyOracle()
        >>> space = Ell(10.0, np.array([0.0, 0.0]))
        >>> x, _, niter = cutting_plane_optim(omega, space, 0.0, Options())
        >>> x is not None
        True
    """
    if options is None:
        options = Options()
    _apply_options(space, options)
    tsq_prev: Optional[float] = None
    x_best = None
    for niter in range(options.max_iters):
        # Get optimality/feasibility cut and possible better g
        cut, gamma1 = omega.assess_optim(space.xc(), gamma)
        if gamma1 is not None:  # Found better objective value
            gamma = gamma1
            x_best = copy.copy(space.xc())
            status = space.update_central_cut(cut)  # Focus search around improvement
        else:
            status = space.update_bias_cut(cut)  # Maintain feasibility
        if status == CutStatus.Unknown:  # Numerical breakdown
            return SolverResult((x_best, gamma, niter), SolverStatus.Failed)
        if status != CutStatus.Success:
            outcome = (
                SolverStatus.Success if x_best is not None else SolverStatus.Infeasible
            )
            return SolverResult((x_best, gamma, niter), outcome)
        tsq = space.tsq()
        if tsq < options.tolerance:
            outcome = (
                SolverStatus.Success if x_best is not None else SolverStatus.Infeasible
            )
            return SolverResult((x_best, gamma, niter), outcome)
        if options.stall_guard and _stalled(tsq, tsq_prev):
            outcome = (
                SolverStatus.Success if x_best is not None else SolverStatus.Stalled
            )
            return SolverResult((x_best, gamma, niter), outcome)
        tsq_prev = tsq
    return SolverResult((x_best, gamma, options.max_iters), SolverStatus.MaxIters)


class OptimQState:
    """State machine for the discrete cutting-plane method.

    Encapsulates the mutable state of `cutting_plane_optim_q`: the
    best-so-far solution `x_best` and the `retry` phase flag. The `on_update`
    transition maps a CutStatus (plus the oracle's `more_alt` hint) onto a
    control-flow outcome.

    Note:
        State pattern: the driver loop asks the machine for its current phase
        (retry), feeds it each oracle/space result, and stops when `on_update`
        returns False. The retry/termination bookkeeping that used to be
        scattered through the loop now lives in one place.

    Args:
        None.

    Attributes:
        x_best: Best-so-far discrete solution (None until first improvement).
        retry: Whether the next assessment is a retry (reuse cached point).

    Examples:
        >>> state = OptimQState()
        >>> state.x_best is None, state.retry
        (True, False)
        >>> state.on_shrunk(7)
        >>> state.x_best
        7
        >>> state.on_update(CutStatus.Success, False)
        True
        >>> state.on_update(CutStatus.NoSoln, True)
        False
        >>> state.on_update(CutStatus.NoEffect, False)
        False
        >>> state.on_update(CutStatus.NoEffect, True), state.retry
        (True, True)
    """

    def __init__(self) -> None:
        self.x_best = None  # type: ignore[assignment]
        self.retry = False

    def on_shrunk(self, x_q: ArrayType) -> None:
        """Transition on a newly obtained (shrunk) best solution.

        Args:
            x_q: The new best discrete point.
        """
        self.x_best = x_q

    def on_update(self, status: CutStatus, more_alt: bool) -> bool:
        """Transition on the space update result.

        Args:
            status: CutStatus returned by space.update_q.
            more_alt: Whether the oracle has more alternative cuts.

        Returns:
            True to keep iterating; False to stop.
        """
        if status == CutStatus.Success:
            self.retry = False
            return True
        if status == CutStatus.NoSoln:
            return False
        if status == CutStatus.NoEffect:
            if not more_alt:  # Exhausted alternative cuts
                return False
            self.retry = True  # Retry with discrete solution
        return True


def cutting_plane_optim_q(
    omega: OracleOptimQ[ArrayType],
    space_q: SearchSpace[ArrayType],
    gamma: float,
    options: Optional[Options] = None,
) -> Tuple[Optional[ArrayType], float, int]:
    """Cutting-plane method for discrete convex optimization.

    Handles quantized solutions through:
    - Continuous relaxation with rounding
    - Retry mechanism for discrete feasibility checks
    - Adaptive cut management for discrete solutions

    Process Flow:
    1. First attempt with continuous solution
    2. If feasible, round to nearest integer solution
    3. Verify discrete solution feasibility
    4. Generate cuts adjusted for rounding effects

    Args:
        omega: Discrete optimization oracle
        space_q: Quantized search space
        gamma: Initial best objective value
        options: Algorithm parameters

    Returns:
        (Best discrete solution, achieved g, iterations)

    Examples:
        >>> import numpy as np
        >>> from ellalgo.ell_config import CutStatus
        >>> class Space:
        ...     def xc(self):
        ...         return np.array([0.0, 0.0])
        ...     def tsq(self):
        ...         return 1.0
        ...     def update_q(self, cut):
        ...         return CutStatus.Success
        >>> class Oracle:
        ...     def assess_optim_q(self, xc, gamma, retry):
        ...         return (None, np.array([0.0, 0.0]), 1.0, False)
        >>> opt = Options()
        >>> opt.max_iters = 2
        >>> x_best, gamma, niter = cutting_plane_optim_q(
        ...     Oracle(), Space(), 0.0, opt
        ... )
        >>> x_best is not None, gamma, niter
        (True, 1.0, 1)
    """
    if options is None:
        options = Options()
    _apply_options(space_q, options)
    state = OptimQState()
    tsq_prev: Optional[float] = None
    for niter in range(options.max_iters):
        # Get cut and possible discrete solution
        cut, x_q, gamma1, more_alt = omega.assess_optim_q(
            space_q.xc(), gamma, state.retry
        )
        if gamma1 is not None:  # Improved objective value
            gamma = gamma1
            state.on_shrunk(x_q)
        status = space_q.update_q(cut)
        if status == CutStatus.Unknown:  # Numerical breakdown
            return SolverResult((state.x_best, gamma, niter), SolverStatus.Failed)
        if not state.on_update(status, more_alt):
            outcome = (
                SolverStatus.Success
                if state.x_best is not None
                else SolverStatus.Infeasible
            )
            return SolverResult((state.x_best, gamma, niter), outcome)
        tsq = space_q.tsq()
        if tsq < options.tolerance:
            outcome = (
                SolverStatus.Success
                if state.x_best is not None
                else SolverStatus.Infeasible
            )
            return SolverResult((state.x_best, gamma, niter), outcome)
        if options.stall_guard and _stalled(tsq, tsq_prev):
            outcome = (
                SolverStatus.Success
                if state.x_best is not None
                else SolverStatus.Stalled
            )
            return SolverResult((state.x_best, gamma, niter), outcome)
        tsq_prev = tsq
    return SolverResult((state.x_best, gamma, options.max_iters), SolverStatus.MaxIters)


def bsearch(
    omega: OracleBS, intrvl: Tuple[Any, Any], options: Optional[Options] = None
) -> Tuple[Any, int]:
    """Binary search with feasibility oracle.

    Operates on monotonic objectives by:
    1. Maintaining upper/lower bounds
    2. Testing mid-point feasibility
    3. Halving search interval each iteration

    Args:
        omega: Binary search oracle implementing assess_bs()
        intrvl: (lower, upper) bound tuple
        options: Control parameters

    Returns:
        (Best g found, iterations used)

    Examples:
        >>> from ellalgo.cutting_plane import bsearch
        >>> from ellalgo.ell_config import Options
        >>> class MyOracle:
        ...     def assess_bs(self, gamma):
        ...         return gamma > 0.5
        >>> omega = MyOracle()
        >>> upper, niter = bsearch(omega, (0.0, 1.0), Options())
        >>> upper > 0.5
        True
        >>> bsearch(omega, (0.0, 1.0))[0] > 0.5
        True
        >>> bsearch(omega, (1.0, 1.0))[1]
        0
        >>> opt = Options()
        >>> opt.max_iters = 0
        >>> bsearch(omega, (0.0, 1.0), opt)[1]
        0
    """
    if options is None:
        options = Options()
    lower, upper = intrvl
    T = type(upper)  # Preserve numerical type (int/float)
    for niter in range(options.max_iters):
        tau = half_nonnegative(upper - lower)
        if tau < options.tolerance:  # Convergence check
            return SolverResult((upper, niter), SolverStatus.Success)
        gamma = T(lower + tau)
        # The midpoint stops moving once the bracket reaches floating-point
        # resolution. `tau < options.tolerance` is then unreachable for any
        # realistic scale (tolerance defaults to 1e-20, while the interval
        # underflows at ~1e-16 of its own magnitude), so without this guard the
        # loop would spin until max_iters without refining anything.
        if not lower < gamma < upper:
            return SolverResult((upper, niter), SolverStatus.Success)
        if omega.assess_bs(gamma):  # Feasible -> move upper bound down
            upper = gamma
        else:  # Infeasible -> move lower bound up
            lower = gamma
    return SolverResult((upper, options.max_iters), SolverStatus.MaxIters)


class BSearchAdaptor(OracleBS):
    """Adapter for using feasibility oracle in binary search.

    Enables g-parameterized feasibility checks for:
    maximize g
    s.t. Exists x feasible for given g

    Maintains state between binary search iterations for efficiency.

    Examples:
        >>> import numpy as np
        >>> from ellalgo.ell import Ell
        >>> class Oracle:
        ...     def update(self, gamma):
        ...         self.gamma = gamma
        ...     def assess_feas(self, xc):
        ...         return (np.array([1.0, 1.0]), 0.0) if xc[0] + xc[1] > 0 else None
        >>> adaptor = BSearchAdaptor(Oracle(), Ell(10.0, np.zeros(2)))
        >>> adaptor.x_best.tolist()
        [0.0, 0.0]
        >>> adaptor.assess_bs(1.0)
        True
        >>> class InfeasibleOracle(Oracle):
        ...     def assess_feas(self, xc):
        ...         return (np.array([1.0, 1.0]), 0.0)
        >>> BSearchAdaptor(InfeasibleOracle(), Ell(10.0, np.zeros(2))).assess_bs(1.0)
        False
    """

    def __init__(
        self, omega: OracleFeas, space: SearchSpace, options: Optional[Options] = None
    ) -> None:
        """
        :param omega: g-parameterized feasibility oracle
        :param space: Search space for feasibility subproblems
        :param options: Cutting-plane parameters for subproblems
        """
        self.omega = omega  # Gamma-sensitive feasibility oracle
        self.space = space  # Search space for subproblems
        self.options = options if options is not None else Options()

    @property
    def x_best(self) -> Any:
        """Current best feasible solution candidate."""
        return self.space.xc()

    def assess_bs(self, gamma: Num) -> bool:
        """Test feasibility for given g value.

        Implementation:
        1. Clone current search space state
        2. Update oracle with new g value
        3. Solve feasibility subproblem
        4. Update main space if feasible solution found
        """
        space = self.space.clone()  # Isolate subproblem space
        self.omega.update(gamma)  # Set current g level
        x_feas, _ = cutting_plane_feas(self.omega, space, self.options)
        if x_feas is not None:  # Feasible solution found
            self.space.set_xc(x_feas)  # Update main search space
            return True
        return False
