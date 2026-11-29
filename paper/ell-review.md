---
title: "The Ellipsoid Method and Separation Oracles: A Practical Survey"
bibliography:
  [
    "ellipsoid.bib",
    "fir-ref.bib",
    "Geostatistics.bib",
    "mpcss1.bib",
    "mpcss2.bib",
  ]
csl: "siam-numeric.csl"
abstract: |
  The ellipsoid method is best understood as a companion to interior-point methods rather than a competitor: it solves a different problem, because it does not require the evaluation of all constraint functions. It is the natural choice for convex problems with numerous or even infinite constraints, where an interior-point method cannot even assemble its data, just as an interior-point method is the natural choice when the data are explicit, sparse, and a high-accuracy solution is wanted. The method employs an ellipsoid as a search space and relies on a separation oracle to provide cutting planes for updating it. It is worth noting that the significance of the separation oracle is often overlooked. This article evaluates the utility of the ellipsoid method in three distinct applications: robust convex optimization, semidefinite programming, and parametric network optimization. The effectiveness of separation oracles is assessed for each application. Furthermore, this article addresses the implementation issues associated with the ellipsoid method, including the utilization of parallel cuts for updating the ellipsoid. In certain cases, the use of parallel cuts has been observed to reduce computation time, as evidenced in the context of FIR filter design. The article also considers discrete optimization, demonstrating how the ellipsoid method can be applied to problems involving quantized discrete design variables. The additional effort in oracle implementation is limited to locating the nearest discrete solutions. The advantages of the method are nevertheless bounded: it cannot exploit sparsity in the problem data, and its iteration budget grows as $n^2$, so it is most effective when the number of design variables is moderate; its practical performance further depends on compiled execution, on careful floating-point safeguards (an explicit definiteness check, a stall guard, and distinct failure statuses), and on verification of the separation oracle itself.
---

## Introduction

The reputation of the ellipsoid method is negatively impacted by its perceived slower performance in solving large-scale convex problems when compared to the interior-point method. This perception is, however, an unfair one, because it compares the two methods on the only class of problems where both are applicable, and ignores the class where only one is. In contrast to the interior-point method, the ellipsoid method does not require the explicit evaluation of all constraint functions. Instead, the method employs an ellipsoid as a search space and requires only a separation oracle that furnishes a _cutting plane_ (@sec:cutting_plane). This method is particularly well-suited to problems that involve a moderate number of design variables but have a large number of constraints, or even an infinite number of constraints. The method cannot exploit sparsity in the data, but the separation oracle can exploit structural properties of the problem.

The two methods are therefore companions rather than rivals. An interior-point method is the right instrument when the problem data can be assembled, when the dimension is large, and when the solution must be accurate to many digits; an ellipsoid-driven cutting-plane method is the right instrument when the data cannot be assembled at all, when the specification includes a quantization constraint for which no smooth formulation exists, or when the solver must be small enough to embed in an oracle. @sec:compare makes this division of labour explicit and reports measurements of both methods on the same three problems, chosen to locate the boundary between them rather than to declare a winner.

Despite decades of research into the ellipsoid method [@BGT81], the importance of the separation oracle is often overlooked. This article examines three specific applications: robust convex optimization, network optimization, and semidefinite programming. The effectiveness of separation oracles is assessed for each application.

Beyond surveying oracle techniques, the article contributes original implementation methodology. These contributions include a split representation of the ellipsoid that lowers the per-iteration cost (@sec:search_space), parallel cuts for two-sided constraints (@sec:parallel_cut), a numerically stable factorized update and a floating-point stall guard (@sec:stable_ellipsoid, @sec:termination), the embedding of quantized constraints inside the oracle (@sec:discrete), and a cross-language benchmark against an interior-point solver (@sec:compare). The treatment is therefore both a review of how separation oracles are constructed and a practitioner's account of how the resulting method is made to work. The order of exposition is deliberate: @sec:cutting_plane establishes the cutting-plane framework, @sec:ellipsoid develops the geometry of the search space and its numerical safeguards, and only then does @sec:oracles construct the problem-specific oracles, so that the central, deep, and parallel cut geometries are understood before they are applied.

The geometry of the method is developed in @sec:ellipsoid, before any application. In essence, the method generates a sequence of ellipsoids whose volume is uniformly decreased at each step, thereby ensuring a systematic and consistent approach to volume reduction. The ellipsoid is typically represented as follows:

$$\{x \mid (x - x_c)P^{-1}(x - x_c) \le 1\},$$

where $x_c \in \mathbb{R}^n$ is the center of the ellipsoid. The matrix $P \in \mathbb{R}^{n \times n}$ is symmetric positive definite. In each iteration, the ellipsoid method performs updates to both $x_c$ and $P$. Although updating ellipsoids is a relatively straightforward process that has been implemented for decades, we show that the cost can be reduced by an additional $n^2$ floating-point operations by splitting the matrix $P$ into two parts, namely $\kappa$ and $Q$. This yields the following form:

$$\{ x \mid (x-x_c)Q^{-1}(x-x_c) \le \kappa \}.$$

Moreover, @sec:parallel_cut addresses the utilization of parallel cuts. Some researchers have suggested that this technique does not result in significant improvements. Nevertheless, our findings indicate that in scenarios where specific constraints are subject to narrow upper and lower bounds, such as in the context of FIR filter designs, the incorporation of parallel cuts can markedly reduce the runtime. Furthermore, we demonstrate that when the ellipsoid method is implemented with precision, any update, whether it employs a single cut or a parallel cut, requires at most one square root.

Robust optimization then enters the picture. It incorporates parameter uncertainties into the optimization problem by analyzing the worst-case scenario. The objective is to find a solution that is both reliable and performs optimally under a range of possible parameter values within a specified set of uncertainties. A robust counterpart of a convex problem preserves its convexity, despite the number of constraints growing to infinity. This renders the ellipsoid method an excellent choice for addressing such problems, and an interior-point method one that can only be applied after the infinite family is approximated by finitely many linear pieces. For further details, see @sec:robust.

Furthermore, an illustration is provided of a network optimization scenario in which the ellipsoid method can be utilized. The separation oracle involves the construction of a cutting plane by finding a negative cycle within a network graph. There are algorithms available for finding negative cycles that leverage network locality and other properties, resulting in an efficient implementation of oracles. For a more detailed discussion, please refer to @sec:network.

Finally, @sec:lmi addresses matrix inequalities. Recall that Cholesky or $LDL^\mathsf{T}$ decomposition allows the positive definiteness of a symmetric matrix to be checked efficiently. If a symmetric matrix $A$, with dimensions of $m \times m$, encounters a non-positive diagonal entry during decomposition, and the process is terminated at row $p$, then $A$ cannot be positive definite. In such cases, a witness vector $v$ can be constructed to certify that $A$ is not positive definite. The row-based decomposition and lazy evaluation technique enable the cutting plane to be constructed in $O(p^3)$, thus allowing its use in efficient oracle implementations.

In many practical engineering problems, some design variables may be constrained to discrete forms. Since the cutting-plane method requires only a separation oracle, it can also be used for discrete problems. The only additional effort in the oracle implementation is finding the nearest discrete solution.

## Cutting-Plane Method Revisited {#sec:cutting_plane}

### Convex Feasibility Problem

Let $\mathcal{K}$ be a compact and convex subset of $\mathbb{R}^n$. Consider the following feasibility problem:

1. Find a point $x^* \in \mathbb{R}^n$ in $\mathcal{K}$, or
2. Determine if $\mathcal{K}$ is empty, i.e. if it has no feasible solution.

A separation oracle, also known as a cutting-plane oracle, is the mechanism by which a cutting-plane method accesses a convex set.
When a separation oracle, denoted by $\Omega$, is queried at a given point $x_0 \in \mathbb{R}^n$, it can produce one of the following outputs:

1. It asserts that $x_0$ belongs to $\mathcal{K}$, or
2. Returns a hyperplane separating the point $x_0$ from the set $\mathcal{K}$:

    $$g^\mathsf{T} (x - x_0) + \beta \le 0, g \neq 0, \; \forall x \in \mathcal{K}.$$

The pair $(g, \beta)$ is called a _cutting plane_ because it eliminates the half-space defined by the equation $\{x \mid g^\mathsf{T} (x - x_0) + \beta > 0\}$ from the search space. The following observations are made:

- If $\beta=0$, indicating that $x_0$ is on the boundary of the half-space, the cutting plane is called a _central cut_.
- If $\beta>0$, indicating that $x_0$ is inside the half-space, the cutting plane is called a _deep cut_.
- If $\beta<0$, indicating that $x_0$ is outside the half-space, the cutting plane is called a _shallow cut_.

The convex set $\mathcal{K}$ is typically defined by a set of inequalities $f_j(x) \le 0$ or $f_j(x) < 0$ for $j = 1, \ldots, m$, where $f_j(x)$ represents a convex function. The vector $g \in \partial f(x_0)$ is defined as the _subgradient_ of a convex function $f$ at the point $x_0$ if $f(z) \ge f(x_0) + g^\mathsf{T} (z - x_0)$. Thus, the cut $(g, \beta)$ can be expressed as $(\partial f(x_0), f(x_0))$. Note that if $f(x)$ is differentiable, then we can simply take $\partial f(x_0) = \nabla f(x_0)$.

The cutting-plane method consists of two main elements: a separation oracle, denoted by $\Omega$, and a search space, denoted by $\mathcal{S}$, which is initially chosen large enough to encompass $\mathcal{K}$. For example,

- Polyhedron $\mathcal{P}$ = $\{z \mid C z \preceq d \}$.
- Ellipsoid $\mathcal{E}$ = $\{z \mid (z-x_c)P^{-1}(z-x_c) \le 1 \}$.
- Interval $\mathcal{I}$ = $[l, u]$ (for one-dimensional problem).

Let us denote the center of the current set, denoted by $\mathcal{S}$, as $x_c$. The following is a basic outline of the methodology underlying the cutting-plane method:

1. **Initialization**: The initial stage of the method involves defining a search space $\mathcal{S}$ that is guaranteed to contain a point $x^*$.
2. **Iteration**: In each iteration, the separation oracle is queried at the center $x_c$. If $x_c$ is in $\mathcal{K}$, then the iteration is terminated.
3. **Update**: The smaller search space, denoted by $\mathcal{S}^+$, is computed and contains the half-space from step 2.
4. **Repeat**: Repeat steps 2 and 3 until $\mathcal{S}$ is either empty or sufficiently small.

```{=latex}
\begin{algorithm}[t]
\caption{Cutting-plane feasibility}
\begin{algorithmic}[1]
\Require oracle $\Omega$, initial ellipsoid $\mathcal{E} \supseteq \mathcal{K}$, tolerance $\epsilon$
\Ensure a point $x^\star \in \mathcal{K}$, or ``infeasible''
\Repeat
    \State $x_c \gets \mathrm{center}(\mathcal{E})$
    \State $(\mathit{status}, g, \beta) \gets \Omega(x_c)$
    \If{$\mathit{status} = \mathrm{feasible}$}
        \State \Return $x_c$
    \EndIf
    \State $\mathcal{E} \gets \textsc{Update}(\mathcal{E}, g, \beta)$
\Until{$\operatorname{vol}(\mathcal{E}) < \epsilon$}
\State \Return ``infeasible''
\end{algorithmic}
\end{algorithm}
```

### From Feasibility to Optimization

Let us now turn our attention to the following consideration:

$$
\begin{array}{ll}
    \text{minimize} & f_0(x), \\
    \text{subject to} & x \in \mathcal{K}.
  \end{array}
$$

The objective $f_0(x)$ may be convex or quasiconvex. The aforementioned optimization problem is treated as a feasibility problem with an additional constraint, namely that $f_0(x) \le \gamma$, where $\gamma \in \mathbb{R}$ is called the best-so-far value of $f_0(x)$.
Accordingly, the problem can be reformulated as follows:

$$
\begin{array}{ll}
    \text{minimize} & \gamma, \\
    \text{subject to} & \Phi(x, \gamma) \le 0, \\
                      & x \in \mathcal{K},
  \end{array}
$$

where $\Phi(x, \gamma) \le 0$ is the $\gamma$-sublevel set of $f_0(x)$ when $f_0(x)$ is quasiconvex. For every $x$, $\Phi(x, \gamma)$ is a non-increasing function of $\gamma$, i.e., $\Phi(x, \gamma') \le \Phi(x, \gamma)$ whenever $\gamma' \ge \gamma$. Let $\mathcal{K}_\gamma$ denote the new constraint set.

One straightforward approach to solving the optimization problem is to perform a binary search on $\gamma$ and solve the corresponding feasibility problems at each value of $\gamma$. An alternative approach is to update the current best estimate of $\gamma$ whenever a feasible solution $x_0$ is found such that $\Phi(x_0, \gamma) = 0$.

The following is a basic outline of the operational procedure of the cutting-plane method (optim):

1. **Initialization**: The initial stage of the process entails defining a search space $\mathcal{S}$ that is guaranteed to contain a solution, $x^*$.
2. **Iteration**: In each iteration, the separation oracle is queried at the point $x_c$. A subgradient of the function at $x_c$ must then be computed. This results in the generation of a half-space that is guaranteed to contain $x^*$.
3. If $x_c \in \mathcal{K}_\gamma$, update $\gamma$ such that $\Phi(x_c, \gamma) = 0$.
4. **Update**: The smaller $\mathcal{S}^+$ that contains the half-space from step 2 is computed.
5. **Repeat**: Repeat steps 2 to 4 until $\mathcal{S}$ is either empty or sufficiently small.

Generic cutting-plane method (Optim)

- **Given** an initial $\mathcal{S}$ known to contain $\mathcal{K}_\gamma$.
- **Repeat**
  1. Select a point $x_0$ in $\mathcal{S}$
  2. Query the separation oracle at $x_0$
  3. **If** $x_0 \in \mathcal{K}_\gamma$, update $\gamma$ so that $\Phi(x_0, \gamma) = 0$.
  4. Update $\mathcal{S}$ to a smaller set that covers:
      $$\mathcal{S}^+ = \mathcal{S} \cap \{z \mid g^\mathsf{T} (z - x_0) + \beta \le 0\} $$
  5. **If** $\mathcal{S}^+ = \emptyset$ or it is small enough, exit.

We assume that the oracle takes responsibility for this update.

```{=latex}
\begin{algorithm}[t]
\caption{Cutting-plane optimization}
\begin{algorithmic}[1]
\Require oracle $\Omega$, initial ellipsoid $\mathcal{E} \supseteq \mathcal{K}_{\gamma_0}$
\Ensure best point $x^\star$ and value $\gamma^\star$
\State $\gamma \gets +\infty$
\Repeat
    \State $x_c \gets \mathrm{center}(\mathcal{E})$
    \State $(g, \beta, t) \gets \Omega(x_c, \gamma)$
    \If{$t < \gamma$}
        \State $\gamma \gets t$;\quad $x^\star \gets x_c$;\quad $\mathcal{E} \gets \textsc{CentralCut}(\mathcal{E}, g, \beta)$
    \Else
        \State $\mathcal{E} \gets \textsc{DeepCut}(\mathcal{E}, g, \beta)$
    \EndIf
\Until{$\operatorname{vol}(\mathcal{E}) < \epsilon$}
\State \Return $x^\star, \gamma$
\end{algorithmic}
\end{algorithm}
```

#### Termination Criteria and the Stall Guard {#sec:termination}

The optimization form of the cutting-plane method is often driven by a binary
search on the best-so-far value $\gamma$, and the search terminates when the
width of the current bracket falls below a prescribed tolerance. A common
implementation compares this width, which scales with the magnitude of the
bracket, against an absolute constant. Such a test can never be satisfied: once
the bracket has collapsed to the resolution of floating-point arithmetic, the
midpoint is the only representable point it contains, and the width stalls at
approximately the unit in the last place of the bracket end points. If the
tolerance is smaller than this resolution, the loop stops shrinking but
continues to iterate until an unrelated iteration cap is reached, pinning the
iteration counter and wasting inner subproblem solves on brackets that cannot be
refined further.

The remedy is a stall guard rather than a tighter tolerance. Before accepting
the midpoint, the driver checks whether it is strictly inside the bracket,
$$\gamma = \text{lower} + \tau, \qquad \text{lower} < \gamma < \text{upper},$$
and terminates when this test fails, where $\tau$ is the half-width. When the
guard fires, no further refinement is representable, so terminating cannot
alter the answer; the returned value is identical to the one a converged
tolerance test would have produced. This turns an implementation-dependent
iteration count into one governed by the information content of the
floating-point format. The same caution applies to the volume of the ellipsoid:
an absolute stopping threshold on a quantity that scales with the problem data
should always be paired with a stall detection test.

The same guard is applied to the ellipsoid itself, not only to the binary-search
bracket. Each driver tracks the size measure $\tau^2 = \kappa\omega$ and
terminates with a distinct *stalled* status once that measure stops decreasing
beyond floating-point resolution; a stall is a converged stop rather than a
failure. The guard is enabled by default and is shared by the three
implementations, whose status vocabulary also separates an exhausted search
space (infeasible), an iteration-cap stop, a stall, and a genuine numerical
breakdown.

### Example: Profit Maximization {#sec:profit}

This example is taken from the article "Robust Optimization for Profit Maximization" by Aliabadi (2013) [@Aliabadi2013Robust]. We will consider the following _short-run_ profit maximization problem:

$$
\begin{array}{ll}
   \text{maximize} & p(A x_1^\alpha x_2^\beta) - v_1 x_1 - v_2 x_2, \\
   \text{subject to} & x_1 \le k, \\
                     & x_1 > 0, x_2 > 0,
  \end{array}
$$ {#eq:profit-max-in-original-form}
where the variable $A$ represents the scale of production, while the variables $\alpha$ and $\beta$ denote output elasticities. The $x_i$ and $v_i$ terms refer to the quantity and price of the $i$-th input, respectively. The term $A x_1^\alpha x_2^\beta$ is the Cobb-Douglas production function, which is a widely accepted model used to represent the relationship between inputs and outputs in production. The quantity of $x_1$ is constrained by the constant $k$. The formulation above is not convex. To begin, we will reformulate the problem as follows:

$$\begin{array}{ll}
    \text{maximize} & \gamma, \\
    \text{subject to} & \gamma + v_1 x_1 + v_2 x_2 \le p A x_1^{\alpha} x_2^{\beta}, \\
                      & x_1 \le k, \\
                      & x_1 > 0, x_2 > 0.
  \end{array}
$$

By means of a change of variables, the following convex form of\ @eq:profit-max-in-original-form can be obtained:

$$
\begin{array}{ll}
    \text{maximize} & \gamma, \\
    \text{subject to} & \log(\gamma + v_1 e^{y_1} + v_2 e^{y_2}) -
                    (\alpha y_1 + \beta y_2) \le \log(p\,A), \\
                      & y_1 \le \log k,
  \end{array}
$$

{#eq:profit-in-cvx-form}
where $y_1 = \log x_1$ and $y_2 = \log x_2$.

Some readers may recognize that the problem can also be written in a geometric program by introducing one additional variable [@Aliabadi2013Robust].

## Ellipsoid Method Revisited {#sec:ellipsoid}

The ellipsoid method was introduced independently by Yudin and Nemirovskii [@yudin1976informational] and by Shor [@shor1977cutoff]. Khachiyan [@khachiyan1979polynomial] used it to show that linear programming is solvable in polynomial time, settling the long-standing question of its theoretical complexity; see [@BGT81] for a survey. In practice, however, the simplex method is much faster, despite its exponential worst-case complexity.

This section isolates the machinery that every application shares and that no oracle can improve upon: the shape of the search space, the arithmetic of a single cut, and the numerics that keep that arithmetic honest over tens of thousands of iterations. The oracles of @sec:oracles plug into this machinery but never modify it, so a reader who understands the three cut types here can read each application as a statement about how one more constraint family is turned into a cut.

### Basic Ellipsoid Method

An ellipsoid $\mathcal{E}_k(x_k, P_k)$ is specified as a set
$$\{x \mid (x-x_k) P^{-1}_k (x - x_k) \le 1 \}, $$
where $x_k \in \mathbb{R}^n$ is the center of the ellipsoid and $P_k \in \mathbb{R}^{n \times n}$ is a positive definite matrix.

**Example**: For a 2D ellipsoid centered at (0,0) with P = [[4,0],[0,1]], the set would be all points $(x,y)$ satisfying $x^2/4 + y^2 \le 1$.

\begin{figure}
\centering
\begin{tikzpicture}[scale=0.6]
\draw[top color=lightgray, bottom color=lightgray] plot[smooth, tension=.7] coordinates {(-3,2) (-5,2) (-6,4) (-5,5) (-3,4) (-3,2)};
\node at (-5,4) {$\mathcal{K}$};
\draw (0,8) -- (-3,-2);
\draw [fill=qqqqff] (-1,3) circle (1.5pt)
node [above right] {$x_k$};
\draw (-1,3) ellipse (7 and 3);
\node at (5,4) {$\mathcal{E}_k$};
\end{tikzpicture}
\caption{Ellipsoid, feasible region, and cut}
\label{fig:ellipsoid}
\end{figure}

Updating the ellipsoid (deep-cut)

Calculation of minimum volume ellipsoid covering:
$$\mathcal{E}_k \cap \{z \mid g^\mathsf{T} (z - x_k) + \beta \le 0 \}$$
Let $\tilde{g} = P_k\,g$, $\tau^2 = g^\mathsf{T} P_k g$. We can make the following observations:

1. If $n \cdot \beta < -\tau$ (shallow cut), then no smaller ellipsoid can be found.

2. If $\beta > \tau$, then intersection is empty.

3. Otherwise,
   $$
   x_c^+ = x_c - \frac{\rho}{ \tau^2 } \tilde{g}, \qquad
     P^+ = \delta\cdot\left(P - \frac{\sigma}{ \tau^2 } \tilde{g}\tilde{g}^\mathsf{T}\right)
   $$
   where
   $$
   \rho = \frac{ \tau+n\beta}{n+1}, \qquad
     \sigma = \frac{2\rho}{ \tau+\beta}, \qquad
     \delta = \frac{n^2(\tau^2 - \beta^2)}{(n^2 - 1)\tau^2}
   $$

**Example**: For $n=2$, $\tau=2$, $\beta=1$:
$\rho = (2+2*1)/3 = 1.33$, $\sigma = 2*1.33/3 = 0.89$, $\delta = 4*(4-1)/(3*4) = 1$

Even better, split $P$ into two factors, $\kappa$ and $Q$. Let $\tilde{g} = Q g$, $\omega = g^\mathsf{T}\tilde{g}$, and $\tau = \sqrt{\kappa\omega}$.

$$
x_c^+ = x_c - \frac{\rho}{\omega} \tilde{g}, \qquad
  Q^+ = Q - \frac{\sigma}{\omega} \tilde{g}\tilde{g}^\mathsf{T}, \qquad
  \kappa^+ = \delta\cdot\kappa
$$

Reduce $n^2$ multiplications per iteration. Note that:

- The determinant of $Q$ decreases monotonically.

- The range of $\delta$ is $(0, n^2/(n^2 - 1))$.

#### The Ellipsoid as a Search Space and Its Initialization {#sec:search_space}

The cutting-plane framework leaves the choice of search space open, and the efficiency of the method depends on three requirements: the set must be representable with few parameters, it must admit a closed-form update, and it must be guaranteed to contain the feasible region after every cut. The ellipsoid meets all three. It is the minimum-volume body, among those described by a quadratic form, that is (i) specified by $O(n^2)$ parameters, (ii) updated by explicit formulas, and (iii) known to contain the admissible set by induction. The first property distinguishes it from a general polyhedron, whose constraint count can grow without bound as cuts accumulate; the second distinguishes it from an arbitrary convex body, for which the minimum-volume enclosing update has no closed form.

In the split representation used throughout this article, the current ellipsoid is
$$\mathcal{E} = \{\, x \mid (x - x_c)^\mathsf{T} Q^{-1} (x - x_c) \le \kappa \,\},$$
where $x_c$ is the center, $Q$ is symmetric positive definite and encodes the shape, and $\kappa > 0$ is the scale factor. The two pieces play distinct roles: the eigenvectors of $Q$ give the principal axes and the eigenvalues give the squared axis lengths up to the factor $\kappa$. Equivalently, the $i$-th semi-axis has length $\sqrt{\kappa\,\lambda_i(Q)}$, where $\lambda_i(Q)$ is the $i$-th eigenvalue, and the volume is
$$\operatorname{vol}(\mathcal{E}) = \kappa^{n/2} \sqrt{\det Q}\;\operatorname{vol}(\mathcal{B}^n),$$
with $\mathcal{B}^n$ the unit ball. The product $\kappa^{n/2}\sqrt{\det Q}$ is the quantity tracked by the convergence analysis, and it explains why the update is expressed as a multiplicative change of $\kappa$ together with a rank-one modification of $Q$.

The initial ellipsoid must be certified to contain the feasible set, and two constructions are standard. If a bound $R$ on the solution norm is known, the ball $Q = I$, $\kappa = R^2$ centered at the origin suffices. If a bounding box $l \le x \le u$ is known, the center is taken at the midpoint and a ball of radius $\lVert u - l \rVert_2/2$, that is $Q = I$ and $\kappa = (\lVert u - l \rVert_2/2)^2$, contains the entire box and therefore the feasible set. Because each iteration multiplies the volume by a factor bounded away from one, enlarging the initial volume by a factor $V$ adds only $2n\ln V$ iterations, so a conservative initialization costs logarithmically; an initialization that fails to contain the feasible set, by contrast, invalidates the method outright. This asymmetry is the reason a safe but loose starting ellipsoid is usually preferred to an aggressive one.

#### Numerical Drift and the Stable $LDL^\mathsf{T}$ Variant {#sec:stable_ellipsoid}

The representation above updates $Q$ directly and relies on the accumulation of rank-one downdates to preserve positive definiteness. In exact arithmetic it does; in floating-point arithmetic it need not. Over the thousands of iterations that a typical problem requires, rounding errors in the repeated rank-one updates can drive an eigenvalue of $Q$ through zero, after which $Q$ is no longer positive definite, the scalar $\omega = g^\mathsf{T} Q g$ can become negative or denormal, and the iteration produces meaningless points or non-finite values. The failure is silent: the method keeps iterating and eventually returns a point that does not satisfy the constraints.

A numerically stable variant avoids this by maintaining a factorization rather than the full matrix. The shape is written as
$$Q = \kappa\, L\, D\, L^\mathsf{T},$$
where $L$ is unit lower triangular and $D$ is diagonal. A cut is applied by three triangular sweeps,
$$w = L^{-1} g, \qquad z = D^{-1} w, \qquad \omega = w^\mathsf{T} z, \qquad q = L^{-\mathsf{T}} z, \qquad x_c \leftarrow x_c - \frac{\rho}{\omega}\,q,$$
followed by a rank-one update of the pair $(L, D)$ that modifies those factors directly, in the manner of Gill, Murray, and Wright. The cut parameters $(\rho,\sigma,\delta)$ are computed from the same scalar $\tau^2 = \kappa\,\omega$ as before, so the two representations realize the same sequence of cuts in exact arithmetic. The advantage is structural: because the update preserves the unit lower-triangular form of $L$ and the positivity of $D$, positive definiteness of $Q$ is enforced by construction instead of being left to chance.

The stable variant is implemented with pre-allocated scratch buffers, so that the three sweeps and the rank-one update allocate nothing inside the iteration. This matters because the stable path performs more scalar operations than the direct one, and the per-iteration allocations that a naive implementation incurs can dominate its cost.

Empirically the two representations agree closely. On a suite of continuous, robust, and parallel-cut problems the iterates coincided to within $10^{-6}$ in the infinity norm, and the iteration counts differed by at most a fraction of a percent, for instance $83$ versus $83$ on a two-dimensional profit problem and $26,027$ versus $26,125$ on a thirty-two-tap parallel-cut filter. The per-iteration cost is likewise comparable in compiled languages: the stable-to-direct ratio ranged from about $1.07$ to $1.4$ across dimensions up to $256$, and at the largest dimension the stable variant was sometimes the faster of the two. The interpreted setting is different, because there the triangular sweeps are written as scalar loops; unless those loops are vectorized, the stable variant can be more than a hundred times slower at dimension $64$, and the ratio grows with the dimension. The guidance is therefore to prefer the stable variant in compiled code, where it is near-free insurance against numerical drift; to keep the direct representation for rapid prototyping and for interpreted settings in which it has not been vectorized; and to regard the factorization choice as independent of the cut formulas, since the cuts themselves are identical.

Definiteness can be monitored rather than merely hoped for. For the direct representation one may validate the shape at each iteration by attempting a Cholesky factorization, which succeeds exactly when the matrix is positive definite; the test costs $O(n^3)$ and is therefore offered as an opt-in option rather than paid on every iteration. The factored representation admits a cheaper test, because $\kappa L D L^\mathsf{T}$ is positive definite precisely when $\kappa > 0$ and every diagonal entry of $D$ is positive, an $O(n)$ check. Independently of either representation, the cheap algebraic invariants of the update — $\sigma \le 1$, $\delta > 0$, and $\kappa > 0$ — are enforced unconditionally, since a violation of any one of them certifies that accumulated rounding error has corrupted the state. When a check fails, the update reports a distinct numerical-failure status and the driver stops, replacing the silent failure described above with an explicit one.

| Representation | State | Update | Positive definiteness |
|:--|:--|:--|:--|
| Direct | $Q$ | matrix-vector product then rank-one downdate | relied upon, not enforced |
| Stable | $(L, D)$, with $Q = \kappa L D L^\mathsf{T}$ | triangular sweeps then rank-one update of $(L,D)$ | preserved by construction |
: Comparison of the direct and the factorized ellipsoid representations. The cut parameters, and hence the iterates, are the same; only the arithmetic differs. {#tbl:stable_ellipsoid}

### Central Cut

This is the special case $\beta = 0$. It deserves a separate implementation because it is much simpler. Let $\tilde{g} = Q\,g$, $\tau = \sqrt{\kappa\cdot\omega}$,

$$
\rho = \frac{\tau}{n+1}, \qquad
  \sigma = \frac{2}{n+1}, \qquad
  \delta = \frac{n^2}{n^2 - 1}.
$$

**Example**: For $n=3$, $\tau=2$:
$\rho = 2/4 = 0.5$, $\sigma = 2/4 = 0.5$, $\delta = 9/8 = 1.125$

#### Complete Update Parameters for Central, Deep, and Parallel Cuts {#sec:cut_params}

All three cut types share one update map,
$$x_c^+ = x_c - \frac{\rho}{\omega}\tilde g, \qquad Q^+ = Q - \frac{\sigma}{\omega}\tilde g\,\tilde g^\mathsf{T}, \qquad \kappa^+ = \delta\,\kappa,$$
and differ only in the scalar triple $(\rho, \sigma, \delta)$. Throughout,
$$\tilde g = Q g, \qquad \omega = g^\mathsf{T} \tilde g = g^\mathsf{T} Q g > 0, \qquad \tau = \sqrt{\kappa\,\omega}.$$
The cut offset is written $\beta$ throughout, so that $\rho = (\tau + n\beta)/(n+1)$ for a deep cut; no other symbol is used for the same quantity.

A single reference for the symbols shared by every cut type is @tbl:notation.

| Symbol | Quantity | Role |
|:--|:--|:--|
| $g$ | cut normal | subgradient of the violated constraint |
| $\beta$ | cut offset | depth of the cut, positive for a deep cut and zero for a central one |
| $\tilde g$ | $Q g$ | the normal mapped through the shape |
| $\omega$ | $g^\mathsf{T} \tilde g$ | positive scalar measuring $g$ in the shape metric |
| $\tau$ | $\sqrt{\kappa\,\omega}$ | ellipsoid radius along $g$ |
| $\rho$ | center-displacement factor | $x_c^+ = x_c - (\rho/\omega)\tilde g$ |
| $\sigma$ | rank-one factor | $Q^+ = Q - (\sigma/\omega)\tilde g\tilde g^\mathsf{T}$ |
| $\delta$ | scale factor | $\kappa^+ = \delta\kappa$ |
| $Q, \kappa$ | shape and scale | the split representation of @sec:search_space |
: Unified notation for the ellipsoid update, shared by the central, deep, and parallel cuts. {#tbl:notation}

**Central cut** ($\beta = 0$):
$$\rho = \frac{\tau}{n+1}, \qquad \sigma = \frac{2}{n+1}, \qquad \delta = \frac{n^2}{n^2 - 1}.$$

**Parallel central cut** (one plane through the center and one offset by $\beta_1$): with $\alpha^2 = \beta_1^2/\tau^2$, $k = (n/2)\alpha^2$, and $r = k + \sqrt{k^2 + 1 - \alpha^2}$,
$$\rho = \frac{\beta_1}{r+1}, \qquad \sigma = \frac{2}{r+1}, \qquad \delta = \frac{r}{r - 1/n}.$$

**Deep (bias) cut** ($\beta > 0$): with $\eta = \tau + n\beta$,
$$\rho = \frac{\eta}{n+1}, \qquad \sigma = \frac{2\eta}{(n+1)(\tau+\beta)}, \qquad \delta = \frac{n^2}{n^2-1}\cdot\frac{\tau^2 - \beta^2}{\tau^2}.$$
The intersection is empty when $\beta > \tau$; the cut is too shallow for a strictly smaller enclosing ellipsoid to exist when $n\beta < -\tau$; and the expression above applies for $-\tau/n \le \beta \le \tau$. In the optimization setting a bias cut arises with $\beta = f_0(x_0) - \gamma$ whenever the queried point fails the current sublevel set.

**Parallel-bias cut** (two planes at $\beta_1$ and $\beta_2$): the complete formulation, and the one used by the reference implementations, is written in terms of the auxiliary quantities
$$\zeta_1 = \tau^2 - \beta_1^2, \qquad \zeta_2 = \tau^2 - \beta_2^2, \qquad \xi = \sqrt{\zeta_1\zeta_2 + \left(\tfrac{n}{2}(\beta_2^2 - \beta_1^2)\right)^2}.$$
With $\eta = \tau^2 + n\beta_1\beta_2$,
$$\sigma = \frac{2\eta}{\tau^2 + \beta_1\beta_2 + \tfrac{n}{2}(\beta_1+\beta_2)^2 + \xi}, \qquad \rho = \sigma\cdot\frac{\beta_1+\beta_2}{2},$$
$$\delta = \frac{n^2}{(n^2-1)\,\tau^2}\left(\frac{\zeta_1+\zeta_2}{2} + \frac{\xi}{n}\right).$$
This form improves on the expression quoted earlier in terms of the mean offset and its reciprocal square. It remains finite when the two offsets are symmetric, $\beta_1 + \beta_2 = 0$, a configuration for which that earlier expression is undefined and which the accompanying example explicitly flags. It also degenerates correctly: setting $\beta_2 = \tau$ makes the second plane tangent to the ellipsoid, and the parameters then reduce exactly to the deep-cut values with $\beta = \beta_1$. The familiar cases carry over: the intersection is empty when $\beta_1 > \beta_2$; no smaller enclosing ellipsoid exists when $\beta_1\beta_2 < -\tau^2/n$; and the update reduces to the deep cut when $\beta_2^2 > \tau^2$.

**Volume reduction.** Writing $Q^+ = Q - (\sigma/\omega)\tilde g\tilde g^\mathsf{T}$ and applying the matrix-determinant lemma,
$$\det Q^+ = \det Q\left(1 - \frac{\sigma}{\omega}\,g^\mathsf{T} Q g\right) = (1-\sigma)\det Q,$$
so $\det Q$ decreases monotonically, because $\sigma \in (0,1)$ for every admissible cut. The volume ratio is therefore
$$\frac{\operatorname{vol}(\mathcal{E}^+)}{\operatorname{vol}(\mathcal{E})} = \delta^{n/2}(1-\sigma)^{1/2} \le e^{-1/(2n)},$$
the inequality holding for central, deep, and parallel cuts alike. After $k$ iterations the volume is at most $e^{-k/(2n)}$ times the initial volume, so reducing it to a fraction $\epsilon$ requires $k \approx 2n\ln(1/\epsilon)$ iterations; for $n = 10$ and $\epsilon = 10^{-6}$ this is roughly $276$ iterations. The factor $\delta$ lies in $(0, n^2/(n^2-1))$, approaching its upper end as the cut becomes central.

```{=latex}
\begin{algorithm}[t]
\caption{Ellipsoid update (central, deep, or parallel cut)}
\begin{algorithmic}[1]
\Require shape $Q \succ 0$, scale $\kappa$, center $x_c$, cut $(g, \beta)$
\Ensure updated $(Q, \kappa, x_c)$
\State $\tilde g \gets Q g$;\quad $\omega \gets g^\mathsf{T}\tilde g$;\quad $\tau \gets \sqrt{\kappa\,\omega}$
\State $(\rho, \sigma, \delta) \gets \textsc{CutParams}(\beta, \tau, n)$
\State $x_c \gets x_c - (\rho/\omega)\,\tilde g$
\State $Q \gets Q - (\sigma/\omega)\,\tilde g\,\tilde g^\mathsf{T}$
\State $\kappa \gets \delta\,\kappa$
\State \Return $(Q, \kappa, x_c)$
\end{algorithmic}
\end{algorithm}
```

### Parallel Cuts {#sec:parallel_cut}

The oracle returns a pair of cuts instead of a single cut. The pair is given by $g$ and $(\beta_1, \beta_2)$ such that:

$$
\begin{array}{l}
    g^\mathsf{T} (x - x_c) + \beta_1 \le 0, \\
    g^\mathsf{T} (x - x_c) + \beta_2 \ge 0,
  \end{array}
$$

for all $x \in \mathcal{K}$.

Only a linear inequality can produce such a parallel cut:
$$ l \le a^\mathsf{T} x + b \le u, \qquad L \preceq F(x) \preceq U.$$

They usually provide faster convergence.

![Parallel cuts: the two planes $g^\mathsf{T}(x - x_c) + \beta_1 = 0$ and $g^\mathsf{T}(x - x_c) + \beta_2 = 0$ share a normal, so the ellipsoid can consume both constraints in one update instead of two.](ellipsoid.files/parallel_cut.pdf){#fig:parallel_cut width="80%"}

Updating the ellipsoid.

Let $\tilde{g} = Q\,g$, $\tau^2 = \kappa\cdot\omega$.

- If $\beta_1 > \beta_2$, intersection is empty.

- If $\beta_1 \beta_2 < -\tau^2/n$, no smaller ellipsoid can be found.

- If $\beta_2^2 > \tau^2$, it reduces to a deep cut with $\beta = \beta_1$.

Otherwise,

$$
x_c^+ = x_c - \frac{\rho}{\omega} \tilde{g}, \qquad
    Q^+ = Q - \frac{\sigma}{\omega} \tilde{g}\tilde{g}^\mathsf{T}, \qquad
    \kappa^+ = \delta \kappa.
$$

where

$$
\begin{array}{lll}
      \bar{\beta} &=& (\beta_1 + \beta_2)/2, \\
      \xi^2 &=& (\tau^2 - \beta_1^2)(\tau^2 - \beta_2^2) + (n(\beta_2 - \beta_1)\bar{\beta})^2, \\
      \rho &=& \bar{\beta}\,\sigma, \\
      \delta &=& \frac{n^2}{(n^2-1)\tau^2}\left(\tau^2 - \frac{\beta_1^2 + \beta_2^2}{2} + \frac{\xi}{n}\right),
\end{array}
$$

with $\sigma$ taken from the $\zeta$-formulation of @sec:cut_params. That formulation involves no mean offset and therefore remains finite when $\bar{\beta} = 0$; a mean-offset expression would divide by $\bar{\beta}^2$ and fail in that symmetric case.

**Example**: for $n=2$, $\tau=2$, $\beta_1=-1$, and $\beta_2=1$, the mean offset vanishes, $\bar{\beta}=0$, so a mean-offset formula for $\sigma$ is undefined. The $\zeta$-formulation of @sec:cut_params instead yields a finite value, which is exactly why that symmetric case needs special handling.

## Oracle Constructions for Three Applications {#sec:oracles}

Each of the three applications below has the same shape: the constraint set is
described implicitly, through a family that is too large or too structured to be
evaluated in full, and the oracle answers a single query by naming one violated
member of that family. The ellipsoid machinery of @sec:ellipsoid is used
unchanged; what differs is only how a constraint family becomes a cut.

- Robust convex optimization

  - oracle technique: affine arithmetic for the worst-case scenario

- Parametric network potential problem

  - oracle technique: negative cycle detection

- Semidefinite programming
  - oracle technique: row-based Cholesky factorization

Two case studies follow the survey: a lowpass filter design whose two-sided
magnitude specification is exploited as the parallel cut of @sec:parallel_cut,
and a maximum-likelihood covariance estimate whose criterion is a difference of
convex functions and is therefore solved by a sequence of convex subproblems
(@sec:ccp).

### Robust Convex Optimization {#sec:robust}

Robust optimization addresses parameter uncertainty by optimizing for the worst case, which yields solutions that stay reliable across an entire uncertainty set. This study treats profit maximization as a robust geometric program under interval uncertainty. The authors work with the Cobb-Douglas production function and approximate the robust counterpart by piecewise convex linear functions, expressed as a geometric program; an illustrative example follows.

Here the model parameters are represented as intervals, and the authors provide upper and lower piecewise convex linear approximations of the robust counterpart, which can be solved by interior-point methods.

For the purposes of this discussion, we will consider:

$$
\begin{array}{ll}
    \text{minimize} & \sup_{q \in \mathcal{Q}} f_0(x, q), \\
    \text{subject to} & f_j(x, q) \le 0, \;
            \forall q \in \mathcal{Q}, \; j = 1,2,\ldots,m,
  \end{array}
$$ {#eq:robust-optim}
where $q$ denotes the vector of uncertain parameters.
The issue can be rephrased as follows:
$$\begin{array}{ll}
    \text{minimize} & \gamma, \\
    \text{subject to} & f_0(x, q) \le \gamma, \\
                      & f_j(x, q) \le 0, \;
            \forall q \in \mathcal{Q}, \; j = 1,2,\ldots,m.
  \end{array}
$$

#### Algorithm

The oracle is responsible for determining the following:

- If $f_j(x_0, q) > 0$ for some $j$ and $q = q_0$, then the cut $(g, \beta)$ is equal to $(\partial f_j(x_0, q_0), f_j(x_0, q_0))$.
- If $f_0(x_0, q) \ge \gamma$ for some $q = q_0$, then the cut $(g, \beta)$ is equal to $(\partial f_0(x_0, q_0), f_0(x_0, q_0) - \gamma)$.
- Otherwise, if $x_0$ is feasible, then
  - Let $q_{\max} = \operatorname*{arg\,max}_{q \in \mathcal{Q}} f_0(x_0, q)$.
  - $\gamma := f_0(x_0, q_{\max})$.
  - The cut $(g, \beta)$ is equal to $(\partial f_0(x_0, q_{\max}), 0)$.

#### Example: Robust Profit Maximization {#sec:profit-rb}

Let us revisit the profit maximization problem in @sec:profit. The model parameters are subject to uncertainty over a given interval. Let us now consider the case in which the parameters $\alpha$, $\beta$, $p$, $v_1$, $v_2$, and $k$ are subject to interval uncertainties, as outlined in [@Aliabadi2013Robust]:

$$
\begin{array}{rcl}
\alpha - \varepsilon_1 \le & \hat{\alpha} & \le \alpha + \varepsilon_1 \\
\beta - \varepsilon_2 \le & \hat{\beta} & \le \beta + \varepsilon_2 \\
p - \varepsilon_3 \le & \hat{p}    & \le p + \varepsilon_3 \\
v_1 - \varepsilon_4 \le & \hat{v}_1 & \le v_1 + \varepsilon_4 \\
v_2 - \varepsilon_5 \le & \hat{v}_2 & \le v_2 + \varepsilon_5 \\
k - \varepsilon_6 \le & \hat{k}    & \le k + \varepsilon_6
\end{array}
$$

The problem formulation of the robust counterpart considering the worst-case scenario is:

$$
\begin{array}{ll}
    \text{max} & \gamma \\
    \text{subject to} & \log(\gamma + \hat{v}_1 e^{y_1} + \hat{v}_2 e^{y_2}) -
                        (\hat{\alpha} y_1 + \hat{\beta} y_2) \le \log(\hat{p}\,A) \\
                & y_1 \le \log \hat{k}.
  \end{array}
$$

The piecewise convex linear approximation of [@Aliabadi2013Robust] makes the robust counterpart tractable for interior-point algorithms, but it requires substantial programming effort and yields inherently imprecise solutions. Both drawbacks are avoided by the cutting-plane method. In this simple example the worst-case scenario occurs when:

- $\hat{p} = p - \varepsilon_3$, $\hat{k} = k - \varepsilon_6$
- $\hat{v}_1 = v_1 + \varepsilon_4$, $\hat{v}_2 = v_2 + \varepsilon_5$,
- if $y_1 > 0$, $\hat{\alpha} = \alpha - \varepsilon_1$; otherwise $\hat{\alpha} = \alpha + \varepsilon_1$
- if $y_2 > 0$, $\hat{\beta} = \beta - \varepsilon_2$; otherwise $\hat{\beta} = \beta + \varepsilon_2$

It is even possible to reuse the original oracle to compose the robust counterpart.

It should be noted that the "argmax" may be non-convex, which may make it challenging to solve. For more complex problems, one potential approach is to utilize affine arithmetic as a computational aid [@liu2007robust].

#### Affine Arithmetic and the Worst-Case Oracle {#sec:affine}

The robust oracle for @eq:robust-optim must repeatedly evaluate the worst-case
value $\sup_{q \in \mathcal{Q}} f_j(x, q)$ and differentiate it with respect to
$x$. When $\mathcal{Q}$ is a box, that is, the Cartesian product of finitely
many intervals, the naive strategy evaluates $f_j$ at every vertex of the box.
The number of vertices is exponential in the number of uncertain parameters, so
this scenario-enumeration oracle is affordable only for a handful of
uncertainties and is poorly suited to the cutting-plane method, which may
require many oracle calls along the trajectory.

Affine arithmetic replaces enumeration by a first-order propagation of
uncertainty. Each uncertain parameter is written once in the form
$$\hat{q} = q_0 + \sum_{k=1}^{K} q_k\,\epsilon_k, \qquad \epsilon_k \in [-1, 1],$$
where $q_0, \ldots, q_K$ are known constants and the symbols $\epsilon_k$ are
independent. Every intermediate quantity produced while evaluating
$f_j(x, \cdot)$ is kept in the same affine representation. Addition and
multiplication by constants are exact, whereas a general nonlinear operation is
replaced by its affineization together with an error term that bounds the
residual curvature. The essential point is that, for a fixed $x$, the
propagated coefficients are obtained at a cost proportional to the size of the
expression and to the number of symbols $K$, independently of the number of
vertices of $\mathcal{Q}$.

Because the resulting form is affine in the symbols, its range over the box is
available in closed form. Writing the affine approximation of the $j$-th
constraint as
$$f_j(x, q) \approx c_0(x) + \sum_{k=1}^{K} c_k(x)\,\epsilon_k,$$
the extreme values of $f_j$ over $\mathcal{Q}$ are
$$\underline{f}_j(x) = c_0(x) - \sum_{k=1}^{K} \lvert c_k(x) \rvert, \qquad
  \overline{f}_j(x) = c_0(x) + \sum_{k=1}^{K} \lvert c_k(x) \rvert.$$
The upper end point $\overline{f}_j(x)$ is the worst-case value predicted by
the affine model, and the sign pattern of the coefficients identifies the
scenario $\epsilon_k = \operatorname{sign}(c_k(x))$ that attains it. The oracle
then evaluates the true functions at that scenario and issues the cut
$(g, \beta) = (\partial f_j(x_0, q_0), f_j(x_0, q_0))$ prescribed in the
algorithm above. If $\overline{f}_j(x) \le 0$ for every $j$ at an accepted
point, the design is certified feasible for all $q \in \mathcal{Q}$.

Two properties make affine arithmetic attractive in this setting. First, it
subsumes ordinary interval arithmetic: by retaining the linear dependence on
each symbol, it removes much of the overestimation caused by the dependency
problem, in which the same variable occurring twice would otherwise be treated
as two independent quantities. Second, its cost grows polynomially rather than
exponentially in the number of uncertain parameters, which is precisely the
regime in which the robust counterpart would otherwise be intractable. The
approach was proposed for robust geometric programming in [@liu2007robust].

#### Residual Error and the Status of the Affine Bound {#sec:affine_error}

The approximation has a residual, and the residual has to be classified before
the oracle can be trusted. Every nonlinear operation is replaced by its
affineization plus an error term that bounds the discarded curvature, so the
propagated affine form is not the function but an enclosure of it. Three
consequences follow, and they are what separates a sound oracle from a merely
convenient one.

First, the enclosure is one-sided in the direction that matters: the upper end
point $\overline{f}_j(x)$ of the affine form overestimates the true worst case,
so $\overline{f}_j(x) \le 0$ certifies feasibility for all $q \in \mathcal{Q}$,
while $\overline{f}_j(x) > 0$ certifies nothing. The oracle therefore uses the
affine model only to propose a scenario, then evaluates the true function at
that scenario and issues a cut only if the true value is in fact positive. The
cut is then exact, because it is built from the true value and the true
subgradient; the residual curvature shows up as a missed opportunity, never as
an invalid cut. An iteration in which the proposed scenario turns out not to be
violated simply produces no cut, and the query is repeated at the next center.

Second, the worst-case scenario is only available in closed form when
$\mathcal{Q}$ is a box. The sign pattern $\epsilon_k = \operatorname{sign}(c_k(x))$
is then admissible by construction. For a polytope, an ellipsoid, or a set
coupled through the parameters, that sign pattern need not lie in
$\mathcal{Q}$; maximizing the affine form over $\mathcal{Q}$ is then itself a
convex, but no longer closed-form, problem, and the solver must project or
repair the proposed scenario before evaluating it. This is a bounded cost,
because the subproblem lives in the space of uncertainty and not in the design
space, but it must be budgeted. If $\mathcal{Q}$ is not convex - a union of
boxes, a set defined by integer restrictions on some of the parameters - the
maximization over it is NP-hard in general, and the oracle cannot resolve it
exactly. The sound fallback is to maximize over a convex relaxation and to
accept the resulting overestimate as the certified bound; the cut remains valid,
because it is built from an exactly evaluated scenario, but the iteration count
deteriorates with the gap between the relaxation and the true set.

Third, overestimation compounds along the expression: each affineization adds
its error term, and a long chain of operations can inflate the bound until it is
useless even though each individual step is valid. The practical remedy is not
a tighter proof but a shorter expression - evaluate part of the model in exact
arithmetic, or split a product into a linear part plus a small residual that is
treated as a fresh symbol. The interval of the bound should be inspected when a
robust oracle refuses points that the true model accepts; a widening bound is
visible in the coefficients long before it becomes a convergence failure.

### Multi-parameter Network Problems {#sec:network}

In the context of network theory, a directed graph, denoted by $G = (V, E)$, represents a network.
Let us consider the following:

$$
\begin{array}{ll}
    \text{minimize} & \gamma, \\
    \text{subject to} & u_i - u_j \le h_{ij}(x, \gamma), \; \forall (i, j) \in E,\\
    \text{variables} &x, u,
  \end{array}
$$

where $h_{ij}(x, \gamma)$ is the weight function of edge $(i,j)$.

It is assumed that the network is of a considerable size, but that the number of parameters is relatively limited. The problem has a feasible solution if and only if $G$ contains no negative cycles. Let $\mathcal{C}$ be a set of all cycles of $G$. The problem can be formulated as follows:

$$
\begin{array}{ll}
    \text{minimize} & \gamma, \\
    \text{subject to} & W_k(x, \gamma) \ge 0, \forall C_k \in \mathcal{C} ,\\
       \text{variables} & x,
\end{array}
$$

where $C_k$ is a cycle of $G$:
$$W_k(x, \gamma) = \sum_{ (i,j)\in C_k} h_{ij}(x, \gamma).$$

The minimum cycle ratio (MCR) problem is a fundamental problem in the analysis of directed graphs. Given a directed graph, the MCR problem seeks to find the cycle with the minimum ratio of the sum of the edge weights to the number of edges in the cycle. In other words, the MCR problem seeks to find the "tightest" cycle in the graph, where the tightness of a cycle is measured by the ratio of the total weight of the cycle to its length.

The MCR problem has numerous applications in the analysis of discrete event systems, including digital circuits and communication networks. It is closely related to other problems in graph theory, such as the shortest path problem and the maximum flow problem. Consequently, efficient algorithms for solving the MCR problem are of great practical importance.

#### Negative Cycle Detection Algorithm

The most time-consuming part of the proposed method is the negative cycle detection, which underscores the importance of selecting an appropriate negative cycle detection algorithm. There are numerous methods for detecting negative cycles in weighted graphs [@cherkassky1999negative]. Tarjan's algorithm [@Tarjan1981negcycle] is one of the fastest in practice and is widely regarded as a benchmark for this purpose [@alg:dasdan_mcr; @cherkassky1999negative].

Howard's method employs policy iteration to find the minimum cycle ratio (MCR) of a directed graph: it maintains a set of candidate cycles and repeatedly updates the cycle of minimum ratio until convergence.

The separation oracle is only required to determine:

- If a negative cycle $C_k$ exists under $x_0$, then the cut is $(g, \beta) = (-\partial W_k(x_0), -W_k(x_0))$.
- If $f_0(x_0) \ge \gamma$, then the cut $(g, \beta)$ = $(\partial f_0(x_0), f_0(x_0) - \gamma)$.
- Otherwise, if $x_0$ is feasible, then
  - $\gamma := f_0(x_0)$.
  - the cut is $(g, \beta) = (\partial f_0(x_0), 0)$.

```{=latex}
\begin{algorithm}[t]
\caption{Separation oracle for the multi-parameter network problem}
\begin{algorithmic}[1]
\Require graph $G = (V, E)$, weights $h_{ij}(\cdot)$, query $(x_0, \gamma_0)$, best value $\gamma$
\Ensure feasible, or a cut $(g, \beta)$
\State evaluate $c_{ij} \gets h_{ij}(x_0, \gamma_0)$ for every $(i,j) \in E$
\State run the chosen detector (Tarjan or Howard) on $c$
\If{a negative cycle $C_k$ is reported}
    \State $W_k \gets \sum_{(i,j) \in C_k} c_{ij}$ \Comment{$W_k < 0$}
    \State \Return cut $\bigl(-\partial W_k(x_0), -W_k(x_0)\bigr)$
\ElsIf{$f_0(x_0) \ge \gamma$}
    \State \Return deep cut $\bigl(\partial f_0(x_0), f_0(x_0) - \gamma\bigr)$
\Else
    \State $\gamma \gets f_0(x_0)$;\quad \Return feasible, central cut $\bigl(\partial f_0(x_0), 0\bigr)$
\EndIf
\end{algorithmic}
\end{algorithm}
```

Two setup choices fix the oracle. The first is which variables the ellipsoid
carries. The formulation in $u$ has one constraint per arc and lives in
$\mathbb{R}^{\lvert V \rvert + m}$, but $u$ can be eliminated: the system
$u_i - u_j \le h_{ij}(x,\gamma)$ is feasible exactly when every cycle has
non-negative weight, so the projected problem has only the $m$ parameters in $x$
as design variables and one constraint per cycle - exponentially many of them,
which is precisely the setting in which a separation oracle is the only way to
access the constraint set. This projection is what makes the method attractive on
a large graph: the dimension is the number of parameters, not the size of the
network. The second choice is the affine form of the weights $h_{ij}(x)$: each
arc carries one term per parameter, and both directions of a nonzero matrix
entry are present, so the graph has $2\,\mathrm{nnz}(A)$ arcs and an oracle call
costs one negative-cycle detection, in time $O(\lvert V \rvert \lvert E \rvert)$
for Tarjan's algorithm and typically less for Howard's. The cut normal
$\partial W_k$ is assembled from the signs of the arcs on the cycle, since $W_k$
is affine in $x$; no matrix-vector product in the design space is needed to
build it.

#### Example: Optimal matrix scalings under the min-max-ratio criterion

The following example is taken from [@orlin1985computing]. As stated by [@orlin1985computing], optimal matrix scaling has a number of practical applications. One such application is in the field of linear programming, where groups of constraints and groups of variables may represent the same physical commodity for which common measurement units are employed. Another application is in telecommunications, where matrix scaling helps optimize signal transmission. Matrix scaling has also been used in approximation theory, to approximate functions of several variables by sums of functions of fewer variables, and in Gaussian elimination, to improve numerical stability when solving linear systems.

Let us consider a matrix $A \in \mathbb{R}^{N\times N}$. A _symmetric scaling_ of $A$ is defined as a matrix $B$ of the form $U A U^{-1}$, where $U$ is a nonnegative diagonal matrix of the same dimension. In accordance with the _min-max criterion_, the objective is to minimize the largest absolute value of $B$'s elements [@orlin1985computing, (Program\ 3)]:

$$
\begin{array}{ll}
    \text{minimize} & \pi \\
    \text{subject to} &  1 \le u_i |a_{ij}| u_j^{-1} \le \Pi, \; \forall a_{ij} \neq 0 , \\
                      & \pi, u_1 \cdot u_N \, \text{positive}. \\
  \end{array}
$$

The authors demonstrate that the problem of determining the optimal symmetric scalings under the min-max criterion can be transformed into a single-parameter network optimization problem. This can be solved efficiently using parametric network algorithms.

Another possible criterion is to minimize the ratio of the largest absolute value of the element $B$ to the smallest. One rationale for employing this criterion is that high ratios impede the efficacy of the simplex method. With this _min-max-ratio_ criterion, the symmetric scaling problem can be formulated as [@orlin1985computing, (Program\ 8)]:

$$
\begin{array}{ll}
    \text{minimize} & \pi/\psi \\
    \text{subject to} &  \psi \le u_i |a_{ij}| u_j^{-1} \le \Pi, \; \forall a_{ij} \neq 0 , \\
                      & \pi, \psi, u_1 \cdot u_N \, \text{positive}. \\
  \end{array}
$$

Let $k' = \log |k|$. Taking logarithms of the variables transforms the program above into a two-parameter network problem:

$$
\begin{array}{ll}
    \text{minimize} & \pi' - \psi' \\
    \text{subject to} & u_i' - u_j' \le \pi' - a_{ij}', \; \forall a_{ij} \neq 0 \,, \\
                      & u_j' - u_i' \le a_{ij}' - \psi', \; \forall a_{ij} \neq 0 \,, \\
    \text{variables} & \pi', \psi', u' \, .
  \end{array}
$$

where $x = (\pi', \psi' )^\mathsf{T}$.
The authors of [@orlin1985computing] assert that they have developed an algorithm for solving multi-parameter problems. Nevertheless, we were unable to identify any follow-up publications that corroborate this assertion. It is noteworthy that the cutting-plane method readily extends the single-parameter network algorithm to accommodate multi-parameter problems.

In this application, the function $h_{ij}(x)$ is defined as follows:

$$
{h}_{ij}(x) = \left\{ \begin{array}{cll}
     -\pi' + a_{ij}', & \forall a_{ij} \neq 0 \, ,\\
     \psi' -a_{ji}', & \forall a_{ji} \neq 0 \, ,\\
\end{array} \right.
$$

Fast algorithms for finding a negative cycle can be found in [@dasdan1998faster; @dasdan2004experimental]. Further applications to clock skew scheduling can be found in [@zhou2015multi].

### Problems Involving Matrix Inequalities {#sec:lmi}

Consider the following problem:

$$
\begin{array}{ll}
    \text{find}        & x, \\
    \text{subject to} & F(x) \succeq 0,
  \end{array}
$$

where $F$ is a matrix-valued function and $F(x) \succeq 0$ means that $F(x)$ is positive semidefinite.
It should be recalled that a matrix $A$ is positive semidefinite if and only if $v^\mathsf{T} A v \ge 0$ for all $v \in \mathbb{R}^N$.
The problem can be transformed into the following form:

$$
\begin{array}{ll}
        \text{find} & x, \\
        \text{subject to}    & v^\mathsf{T} F(x) v \ge 0, \; \forall v \in \mathbb{R}^N.
  \end{array}
$$

Consider the case where $v^\mathsf{T} F(x) v$ is concave for all $v \in \mathbb{R}^N$ with respect to
$x$, then the problem above is convex.
The problem can be reduced to _semidefinite programming_ if the function $F(x)$ is linear with respect to $x$, i.e., $F(x) = F_0 + x_1 F_1 + \cdots + x_n F_n$, where $F_0, F_1, F_2, \dots, F_n$ are constants.

In the field of convex optimization, a **linear matrix inequality (LMI)** is defined as an expression of the form:

$$A(y) = A_0 + y_1 A_1 + y_2 A_2 + \cdots + y_n A_n \succeq 0,$$
where $y = (y_1, \ldots, y_n)$ is a real vector, $A_0, A_1, A_2, \cdots, A_n$ are symmetric matrices, and $A(y) \succeq 0$ is a generalized inequality, meaning that $A(y)$ is a positive semidefinite matrix.

This linear matrix inequality defines a convex constraint on the variable $y$. There are efficient numerical methods for determining the feasibility of an LMI (e.g., whether there exists a vector $y$ such that $A(y) \succeq 0$), as well as for solving convex optimization problems with LMI constraints.

The Cholesky and $LDL^\mathsf{T}$ factorizations that underlie this oracle, together with the row-based witness construction and its $O(p^3)$ complexity, are detailed in the Appendix.

#### Example: Matrix Norm Minimization

Let $A(x) = A_0 + x_1 A_1 + \cdots + x_n A_n$.
Problem $\min_x \| A(x) \|$ can be reformulated as

$$
\begin{array}{ll}
    \text{minimize} & \gamma, \\
    \text{subject to}    & \begin{pmatrix}
                             \gamma\,I_m & A(x) \\
                             A^\mathsf{T}(x) & \gamma\,I_n
                            \end{pmatrix} \succeq 0.
  \end{array}
$$

A binary search on $\gamma$ can be used for this problem.

#### Example: Minimum Eigenvalue and Eigenvalue Optimization {#sec:evp}

A second canonical use of the LMI oracle is the eigenvalue optimization problem
(EVP). Given a symmetric matrix-valued affine function
$A(x) = A_0 + x_1 A_1 + \cdots + x_n A_n$, consider
$$\begin{array}{ll}
    \text{minimize} & \gamma, \\
    \text{subject to} & A(x) \preceq \gamma\, I,
  \end{array}$$
which minimizes the largest eigenvalue $\lambda_{\max}(A(x))$ when $A(x)$ is
symmetric. Reading the constraint as a linear matrix inequality,
$$F(x, \gamma) = \gamma\, I - A(x) \succeq 0,$$
the problem is convex in the augmented variable $(x, \gamma)$, because $F$ is
affine and the cone of positive semidefinite matrices is convex. The ellipsoid
method searches over $(x, \gamma)$, and the oracle must decide whether
$F(x_0, \gamma_0) \succeq 0$ at the queried point.

The oracle is exactly the row-based Cholesky factorization described in the Appendix. If
the factorization $F_{:p,:p} = R_{:p,:p}^\mathsf{T} R_{:p,:p}$ encounters a
non-positive pivot at row $p$, then $F(x_0, \gamma_0)$ is not positive
semidefinite and the vector $v = R_{:p,:p}^{-1} e_p$ satisfies
$$v^\mathsf{T} F_{:p,:p}(x_0, \gamma_0)\, v < 0.$$
Thus $v$ is a direction of negative curvature: it certifies that the quadratic
form defined by $F$ is not nonnegative and, equivalently, that $A(x_0)$ has an
eigenvalue exceeding $\gamma_0$. The separating cut is formed from the same
witness,
$$\bigl(-v^\mathsf{T} \partial F_{:p,:p}(x_0, \gamma_0) v,\;
         -v^\mathsf{T} F_{:p,:p}(x_0, \gamma_0) v\bigr),$$
where the partial derivatives are $-\partial A_{:p,:p}/\partial x_i$ with
respect to $x_i$ and $I$ with respect to $\gamma$. A binary search on $\gamma$
can be layered on top of the feasibility oracle, in the same manner as the
matrix norm minimization example, since the feasible set is monotone in
$\gamma$.

Two specializations deserve mention. When $A(x)$ is diagonal with entries
$x_i$, the constraint $A(x) \preceq \gamma I$ reduces to the linear inequalities
$x_i \le \gamma$, and the EVP becomes an ordinary convex program; this is the
simplest instance in which the LMI oracle degenerates to a coordinatewise
comparison. When $\gamma$ is fixed and $F$ is a single symmetric matrix, the
oracle computes its smallest eigenvalue and returns an associated eigenvector
as the witness, which is the scalar form of the negative-curvature certificate.

#### Random Field [@Schabenberger05]

_Random field_, also known as _stochastic process_, can be regarded as an indexed family of random variables denoted as {$Z(\mathbf{s}): \mathbf{s}\in D$}, where $D$ is a subset of $d$-dimensional Euclidean space $\mathbb{R}^d$. To specify a stochastic process, the joint probability distribution function of any finite subset $(Z(\mathbf{s}_1), \ldots, Z(\mathbf{s}_n))$ must be given in a consistent way, which is called _distribution_ of the process. For ease of analysis, a random field is often assumed to be with _Gaussian_ distribution and is called Gaussian random field.

A random field has several key properties useful in practical problems. The field is _stationary_ under translations, or _homogeneous_, if the distribution is unchanged when the point set is translated. The field is _isotropic_ if the distribution is invariant under any rotation of the whole points in the parameter space. We study the homogeneous isotropic field in this paper.

The _covariance_ $C$ and _correlation_ $R$ of a stochastic process are defined by:
$$C(\mathbf{s}_i,\mathbf{s}_j) = \mathrm{cov}(Z(\mathbf{s}_i),Z(\mathbf{s}_j)) = \mathrm{E}\lbrack (Z(\mathbf{s}_i)-\mathrm{E}\lbrack Z(\mathbf{s}_i)\rbrack)(Z(\mathbf{s}_j)-\mathrm{E}\lbrack Z(\mathbf{s}_j)\rbrack)\rbrack $$
and
$$R(\mathbf{s}_i,\mathbf{s}_j)=C(\mathbf{s}_i,\mathbf{s}_j)/ \sqrt{C(\mathbf{s}_i,\mathbf{s}_i)C(\mathbf{s}_j,\mathbf{s}_j)} $$
respectively for all $\mathbf{s}_i,\mathbf{s}_j\in D$, where $\mathrm{E}\lbrack Z(\mathbf{s})\rbrack$ denotes the expectation of $Z(\mathbf{s})$. Thus a process is homogeneous if $C$ and $R$ depend
only on the separation vector $\mathbf{h}=\mathbf{s}_i-\mathbf{s}_j$. Furthermore, it is isotropic if $C$ and $R$ depend upon $\mathbf{h}$ only through its length $h$, i.e.,

$$
C(\mathbf{s}_i,\mathbf{s}_j)=C(\mathbf{h})=C(h),
$$

$$R(\mathbf{s}_i,\mathbf{s}_j)=R(\mathbf{h})=R(h)=C(h)/C(0).$$
{#eq:corr_def}
If we denote $C(0)$, the variance of $Z(\mathbf{s})$, as $\sigma^2$, then the relationship between covariance and correlation is $C(h)=\sigma^2 R(h)$.

When the two components are considered, the measurement data can still be regarded as a Gaussian random field, but the correlation function will have a discontinuity at the origin. We call this phenomenon "nugget effect" [@Diggle07].

$$
\begin{array}{ll}
   \min_{\kappa, p}   & \| \Omega(p) + \kappa I - Y \| \\
   \text{subject to} & \Omega(p) \succcurlyeq 0, \kappa \ge 0 \; .\\
  \end{array}
$$

Let $\rho(h) = \sum_{i=1}^n p_i \Psi_i(h)$, where the $p_i$ are unknown coefficients to be fitted and the $\Psi_i$ form a family of basis functions. The covariance matrix $\Omega(p)$ can be recast as:
$$\Omega(p) = p_1 F_1 + \cdots + p_n F_n, $$
where $\{F_k\}_{i,j} =\Psi_k( \| s_j - s_i \|_2)$.

#### Difference of Convex Structure {#sec:corr_dc}

The correlation-function estimation problem seeks coefficients $p$ such that
the parametric matrix
$$\Omega(p) = p_1 F_1 + \cdots + p_n F_n, \qquad
  (F_k)_{ij} = \Psi_k(\lVert s_j - s_i \rVert_2),$$
fits a sample covariance $Y$ in a likelihood sense while remaining positive
semidefinite. With a nugget term $\kappa I$, the Gaussian criterion is
$$f(\Omega) = \log\det(\Omega + \kappa I)
              + \operatorname{Tr}\bigl((\Omega + \kappa I)^{-1} Y\bigr),
  \qquad \Omega \succeq 0, \; \kappa \ge 0.$$
The first term is concave, being the logarithm of the determinant composed with
an affine map, and the second term is convex, being the trace of the inverse of
a positive definite matrix composed with $Y \succeq 0$. Consequently $f$ is a
difference of convex functions,
$$f(\Omega) = \underbrace{\operatorname{Tr}(\Omega^{-1} Y)}_{\text{convex } h}
             - \underbrace{\bigl(-\log\det \Omega\bigr)}_{\text{convex } g},$$
and a difference of convex function is in general neither convex nor concave:
it possesses regions of genuine negative curvature, on which a single
application of the ellipsoid method is invalid. The non-convexity is therefore
handled by the convex-concave procedure of @sec:ccp, which replaces the problem
by a sequence of convex subproblems and needs no restriction of the feasible
region beyond $\Omega \succ 0$.

#### Example: Maximum Likelihood estimation

Consider

$$
\begin{array}{ll}
    \min_{\kappa, p} & \log\det(\Omega(p) + \kappa\cdot I) +
                \mathrm{Tr}((\Omega(p) + \kappa\cdot I)^{-1}Y), \\
    \text{subject to} & \Omega(p) \succeq 0, \kappa \ge 0 .
\\
  \end{array}
$$

Note that the first term is concave and the second term is convex, so the criterion is a difference of convex functions rather than a convex one (@sec:corr_dc). It is therefore minimized by the convex-concave procedure of @sec:ccp, which solves a sequence of convex subproblems.

#### Convex-Concave Procedure and Numerical Caveats {#sec:ccp}

Because $f = h - g$ is a difference of convex functions, it can be minimized by
the convex-concave procedure (CCP), also known as majorize-minimize. At the
current iterate $\Omega_k$, the concave term is majorized by its tangent, which
for a concave function lies above the graph:
$$g(\Omega) \le g(\Omega_k) + \operatorname{Tr}\bigl(\Omega_k^{-1}
   (\Omega - \Omega_k)\bigr)
   = \log\det \Omega_k + \operatorname{Tr}\bigl(\Omega_k^{-1}
   (\Omega - \Omega_k)\bigr).$$
Substituting this upper bound gives the convex surrogate
$$S_k(\Omega) = \operatorname{Tr}(\Omega^{-1} Y) + \log\det \Omega_k
   + \operatorname{Tr}\bigl(\Omega_k^{-1}(\Omega - \Omega_k)\bigr)
   \ge f(\Omega),$$
whose gradient at $\Omega_k$ equals $\nabla f(\Omega_k)$. Dropping the constant
terms, the subproblem solved at each step is
$$\min_{\Omega \succ 0} \; \operatorname{Tr}(\Omega^{-1} Y)
   + \operatorname{Tr}(M_k \Omega), \qquad M_k = \Omega_k^{-1},$$
a convex problem that the cutting-plane method can solve with the same LMI
oracle. Because the surrogate is a majorant that touches $f$ at the current
iterate, the iterates are monotone,
$$f(\Omega_{k+1}) \le S_k(\Omega_{k+1}) \le S_k(\Omega_k) = f(\Omega_k),$$
and a fixed point of the procedure is a stationary point of the true
likelihood. The subproblem imposes no bound beyond $\Omega \succ 0$; the
non-convexity is handled entirely by the sequence of convex problems, so the
procedure applies even where a direct application of the ellipsoid method
would be invalid.

The non-convexity is also where a second, subtler bias enters, and it comes
from the feasible region rather than from the surrogate. The likelihood is
defined only for positive definite $\Omega$, and it is tempting to keep the
iterates away from the boundary with a hard trust region, for instance
$\Omega \preceq 2Y$ or an explicit eigenvalue floor. Such a bound is idle when
the model is well specified and the sample is large, but under model
misspecification the unconstrained maximizer lies outside the region, the
iterates are pushed onto its boundary, and the returned estimate carries a bias
that does not shrink as the sample grows: the data pull in one direction, the
constraint holds the estimate back, and no amount of additional information
removes the discrepancy. A hard region is therefore the wrong remedy for an
ill-conditioned criterion. The alternatives preserve consistency. A soft penalty
that is inactive at the solution, or a reparametrization that keeps $\Omega$
positive definite by construction - a Cholesky factor, or the log-determinant
barrier already present in the criterion - constrain the shape of the iterates
without constraining their location. If a hard bound is retained as numerical
protection, it should be checked a posteriori to be inactive; an active bound is
a signal that the model, rather than the optimizer, needs attention.

A numerical caveat applies to the evaluation of the surrogate. The gradient of
the likelihood requires $S = \Omega^{-1}$, and it is tempting to form
$S = R^{-\mathsf{T}} R^{-1}$ from the upper triangular factor $R$ produced by a
Cholesky decomposition $\Omega = R^\mathsf{T} R$. The inverse of a triangular
matrix must be computed by triangular back-substitution; using a general
symmetric positive definite inverse routine silently treats $R$ as symmetric
and, because the off-diagonal terms of a triangular matrix are discarded,
returns $\operatorname{diag}(1/R_{ii})$ instead of $R^{-1}$. Both the objective
and its gradient are then corrupted, and the solver may converge to a point
that is stationary for the wrong function. Triangular factors should always be
inverted with a triangular routine, and the result should be checked against
the identity $\Omega \Omega^{-1} = I$ in a regression test. The same
verification-first discipline is packaged as reusable helpers: one checks that a
returned cut does not separate any known feasible point, one compares a claimed
subgradient against the subgradient inequality by finite differences, and one
validates a negative-curvature witness against $v^\mathsf{T} F v < 0$. Because a
wrong cut produces no error signal, these tests are the only available signal,
and exposing them places the oracle, rather than the solver, under test.

### Example: Lowpass Filter Design with Parallel Cuts {#sec:fir_example}

A typical structure of a digital finite impulse response (FIR) filter is shown in @fig:fir-strctr, where the coefficients $h[0], h[1], \ldots, h[n-1]$ must be determined to meet given specifications. Usually, they can be manually designed using windowing or frequency-sampling techniques [@oppenheim1989discrete].

However, such methods rely heavily on the designer's experience and offer no guarantee of quality. Optimization-based techniques (e.g., [@wu1999fir]) have therefore attracted considerable research effort, and with growing computing power the solution space can be explored effectively.

![A typical structure of an FIR filter\ @mitra2006digital.](ellipsoid.files/fir_strctr.pdf){#fig:fir-strctr width="80%"}

In optimization algorithms, what is particularly interesting is the convex optimization. If a problem is in a convex form, it can be efficiently and optimally solved. Convex optimization techniques are also implementable in designing FIR filters, including the Parks-McClellan algorithm [@park1972chebyshev], METEOR [@steiglitz1992meteor], and peak-constrained least-squares (PCLS) [@selesnick1996constrained; @adams1998peak]. In the mentioned articles, with the help of exchange algorithms (e.g. Remez exchange algorithm), certain FIR filter design problems can be formed as linear or quadratic programs. These are two simple forms of convex optimization, solvable by existing algorithms such as the interior-point method [@boyd2009convex]. Motivated by the resulting optimality, much effort has gone into casting the design problem as a convex one; in particular, [@wu1999fir] uses spectral decomposition [@goodman1997spectral] to formulate FIR design with frequency-domain magnitude constraints as a convex program. More examples are provided in [@davidson2010enriching].

Its time response is
$$y[t] = \sum_{k=0}^{n-1}{h[k]u[t-k]}$$
{#eq:t*res}
where $\mathbf{h} = (h(0), h(1), \ldots, h(n-1))$ are the filter coefficients. Its frequency response $H: [0,\pi] \rightarrow \mathbb{C}$ is
$$H(\omega) = \sum_{m=0}^{n-1}{h(m)e^{-jm\omega}}$$
{#eq:f_res}
where $j = \sqrt{-1}$, $n$ is the order of the filter.
The design of a filter with magnitude constraints is often formulated as a constrained optimization problem of the form

$$
\begin{aligned}
  \min            & \gamma \\
  \text{subject to} & f(\mathbf{x}) \le \gamma \\
                  & g(\mathbf{x}) \le 0.\end{aligned}
$$

{#eq:ori}
where $\mathbf{x}$ is the vector of design variables, $g(\mathbf{x})$ represents the desired filter characteristics and $f(\mathbf{x})$ is the performance metric to be optimized. For example, the magnitude constraints on frequency domain are expressed as
$$L(\omega) \le |H(\omega)| \le U(\omega), \forall \omega\in(-\infty,+\infty)$$
{#eq:mag_cons}
where $L(\omega)$ and $U(\omega)$ are the lower and upper (nonnegative) bounds at frequency $\omega$ respectively. Note that $H(\omega)$ is $2\pi$ periodic and $H(\omega)=\overline{H(-\omega)}$.
Therefore, we can only consider the magnitude constraint on $[0,\pi]$ [@wu1999fir].

Generally, the problem might be difficult to solve, since we can only obtain the global optimal solution with resource-consuming methods, such as branch-and-bound [@davidson2010enriching]. However, the situation is totally different if the problem is convex, where $f(\mathbf{x})$ and $g(\mathbf{x})$ are convex functions. In such a case, the problem can be optimally solved with many efficient algorithms.

Attracted by the benefits, the authors of [@wu1999fir] transformed the originally non-convex problem into a convex form via spectral decomposition:

$$
L^2(\omega) \le R(\omega) \le U^2(\omega), \forall \omega\in(0,\pi)
$$ {#eq:r*con}
where $R(\omega)=\sum_{t=-n+1}^{n-1} r(t)e^{-j\omega t}=|H(\omega)|^2$ and $\mathbf{r}=(r(-n+1),r(-n+2),\ldots,r(n-1))$ are the autocorrelation coefficients. Especially, $\mathbf{r}$ can be determined by $\mathbf{h}$, and vice versa [@wu1999fir]:

$$
r(t) = \sum_{i=-n+1}^{n-1}{h(i)h(i+t)}, t\in\mathbb{Z}.
$$ {#eq:h_r}
where $h(t)=0$ for $t<0$ or $t>n-1$.

Every sampled frequency then contributes a two-sided constraint on the linear
function $A(\omega)^\mathsf{T}\mathbf{r} = R(\omega)$, where the row
$A(\omega) = (1, 2\cos\omega, \ldots, 2\cos((n-1)\omega))$ is the spectrum matrix
of the oracle. That is precisely the situation for which the parallel cut of
@sec:parallel_cut is designed: when a sample violates either bound, the oracle
returns the same normal with the pair of offsets $(\beta_1, \beta_2)$ obtained
from the two bounds, and the ellipsoid consumes both at once instead of one at a
time. The design obtained for $n = 48$ taps is shown in @fig:lowpass; the
stopband peak reaches $-52.4$ dB, and the measurement of @sec:num_parallel shows
that using the paired cut reduces the elapsed time by roughly a factor of twenty
on this problem.

![Lowpass filter design with parallel cuts: (a) impulse response of the $48$-tap filter, and (b) magnitude response in dB. The shaded band is the transition region between the passband edge $0.12\pi$ and the stopband edge $0.20\pi$; the passband ripple is $\pm 0.22$ dB and the stopband peak is $-52.4$ dB. The design is computed by the reference implementation and is regenerated by `figs/lowpass_design.py`.](ellipsoid.files/lowpass.pdf){#fig:lowpass width="100%"}

## Implementation {#sec:impl}

The cutting-plane framework separates naturally into three components with distinct responsibilities: a _search space_ that carries all mutable state, an _oracle_ that encodes the problem, and a _generic algorithm_ that only passes information between the two. This separation is not merely organizational. It is what allows a single, problem-agnostic iteration loop to serve feasibility, continuous optimization, quantized optimization, and one-dimensional binary search, while the problem-specific knowledge remains confined to the oracle.

The search space is the only stateful object. It retains the current center and the shape of the ellipsoid, and it exposes a small interface: report the center, report a scalar measure of the current size, replace the center, and apply a cut. Applying a cut is the only computationally significant operation, since it amounts to a rank-one update of the shape together with a displacement of the center. Different representations of the shape may be substituted without touching the algorithm: a dense ellipsoid, a factorized ellipsoid that maintains an $LDL^\mathsf{T}$ decomposition for numerical stability, or, in one dimension, a single interval described only by its center and radius. Because the algorithm depends on the interface rather than on the representation, the same loop drives all of them.

The oracle is the problem-specific interface. Conceptually, an oracle is queried at a point and answers in one of two ways: the point is acceptable, or the point is rejected and a cutting plane is supplied that separates it from the admissible set. Four variants of this idea suffice for the applications considered here. A _feasibility oracle_ answers membership and returns a single cut when the query is rejected. An _optimization oracle_ additionally receives a mutable best-so-far objective value; when the query improves that value it reports an improvement, which directs the algorithm to take a central cut, and otherwise it reports no improvement, which directs a deeper cut. A _quantized optimization oracle_ applies the same logic to a nearby admissible discrete point rather than to the query itself, and additionally reports whether alternative cuts remain, so that a cut with no effect can be retried. A _binary-search oracle_ answers only whether a candidate objective level is attainable; it is realized by wrapping a feasibility oracle and running a nested feasibility problem at each level, which makes the classical bisection over a quasiconvex objective a special case of the same interface.

The type of cut is carried by the oracle and determines the update rule. A _single cut_ is described by one offset, while a _parallel cut_ is described by a pair of offsets and is appropriate whenever the constraint is a two-sided inequality, as for the magnitude bounds of the filter design. Central and deep cuts are the special cases of a single cut distinguished by the sign of the offset. Making the cut type explicit, rather than passing bare scalars or tuples, has two benefits: the update strategy and the oracle are instantiated with a common cut type, so a mismatch cannot occur, and the mapping from a problem constraint to a cut geometry is documented at the level of the interface.

Each update returns an _update status_, and the algorithm branches on it. A status of success means the ellipsoid was reduced and the iteration continues. A status of no solution means the intersection is empty, which certifies infeasibility and terminates the loop early. A status of no effect means the cut failed to reduce the ellipsoid, which is possible with a shallow quantized cut and triggers a retry when an alternative discrete point is available. A status of unknown covers numerical failures. The generic loops for feasibility, optimization, and quantized optimization differ only in how they combine the oracle reply with the update status; the arithmetic of the ellipsoid itself never appears in them. On a continuous problem, the quantized variant converged in roughly one third of the iterations of the continuous variant, since the admissible discrete set is smaller, and the separation of concerns permitted this reuse without duplicating the algorithm.

### Performance Considerations {#sec:perf}

The cost of the method is dominated by the per-iteration work. Each iteration forms the matrix-vector product $\tilde g = Q g$, evaluates the scalar $\omega = g^\mathsf{T} \tilde g$, and performs a rank-one correction of the shape together with a displacement of the center; only the matrix-vector product is of order $n^2$. The number of iterations is typically between $10^3$ and $10^5$, so the constant factor multiplying this work matters as much as the asymptotic rate. Three practical lessons emerge from a systematic study of implementations in three languages.

First, the bottleneck is rarely where it is expected. Profiling an interpreted implementation showed that the oracle, and not the ellipsoid update, dominated the runtime. The oracle evaluated one short scalar product per constraint, and the sheer number of such calls, each carrying full interpreter dispatch, outweighed the arithmetic they performed. The remedy was to replace the per-constraint callbacks with a single matrix-vector product covering all candidate constraints of a band, followed by boolean masks that locate the first violation. The scan is still performed lazily, so later bands are skipped once an earlier band violates, and the round-robin cursor that determines which constraint is examined next is preserved exactly, since that cursor is what prevents the same cut from being reintroduced indefinitely. On the scan primitive itself, this change reduced the cost by more than an order of magnitude. The lesson is that in interpreted code the cost of the call is usually the cost, not the arithmetic inside it.

Second, per-iteration allocation is a recurring defect. In C++, expression templates over dynamic arrays create temporary vectors for each arithmetic expression, so a sequence of vector operations allocates several temporaries per iteration; writing the same computation as explicit loops into pre-allocated buffers removes them. A related defect is allocating the gradient buffer inside the outer wrapper on every call, even though the numerically stable ellipsoid variant already used a persistent scratch buffer. In the matrix-inequality oracle, a fresh cut vector was constructed on every rejected query; reusing a persistent cut buffer avoided the allocation and the copy. In Rust, a helper that returned a newly allocated vector on every iteration was the single largest cost identified; pre-allocating the destination and writing into it in place removed the tax. The same reasoning applies to the symmetric quadratic form used by the matrix-inequality oracle: summing over the whole matrix does twice the necessary work, whereas summing the upper triangle and doubling the off-diagonal contribution halves it. Finally, constructing array views and invoking a dot product on very short slices makes per-call overhead dominate, and descending to flat slices traversed by plain loops is faster.

Third, several intuitive ports of a successful optimization do not generalize. Flattening a nested array to contiguous storage was slower, a single vector expression that allocated per row was much slower, and assembling a dense matrix in place of a lazy per-element evaluation was slower for small blocks. The reason is that the original scan stops at the first violated constraint, so the partial work it performs is less than the full matrix-vector product that replaces it. In compiled code, early exit can therefore beat vectorization, and a vectorization win observed in an interpreted language must be re-measured before it is ported. This is an instance of the more general rule that one should port the measurement, not the conclusion.

Taken together, these observations give transferable engineering guidance. Measure before optimizing, and capture a baseline honestly by alternating between the two configurations under identical conditions. Distinguish the cost of the number of calls from the cost of the arithmetic inside them; the former usually dominates in interpreted code and the latter in compiled code. Hoist constants that do not change between iterations. Pre-allocate and reuse every buffer that the hot loop touches, and never allocate inside it. Treat consistency across sibling implementations as an optimization in its own right, since the numerically stable variant was already free of the defect that had crept into the classic path. Preserve exact iteration counts on fixed test problems: an unchanged count is strong evidence that an optimization preserved behavior, even when last-bit floating-point noise slightly alters the trajectory. The illustrative speedups reported here range from roughly $1.3$ to $5$ times, depending on language and workload, and are specific to the authors' implementations and machines; they indicate the magnitude of the allocation and call-count effects rather than universal constants.

The section's guidance can be condensed into a short checklist.

| Rule of thumb | Why it matters |
|:--|:--|
| Measure, then optimize; capture the baseline by alternating configurations under identical conditions. | Prevents crediting noise, or a port artifact, as a real gain. |
| Distinguish the cost of the calls from the cost of the arithmetic inside them. | The former dominates in interpreted code and the latter in compiled code; optimizing the wrong one wastes effort. |
| Pre-allocate and reuse every buffer the hot loop touches; never allocate inside it. | Per-iteration allocation was the single largest recurring defect across the C++, Rust, and Python implementations. |
| Prefer the factorized (stable) representation in compiled code; keep the direct one for prototyping or unvectorized interpreted use. | The stable form is near-free insurance when compiled, yet can exceed $100\times$ slower when not. |
| Port the measurement, not the conclusion. | A vectorization win in one language or workload frequently fails to generalize. |
| Preserve exact iteration counts on fixed test problems. | An unchanged count is strong evidence that an optimization preserved behavior. |
| Pair an absolute stopping threshold with a stall test. | A threshold on a scale-dependent quantity cannot terminate at floating-point resolution and otherwise burns inner solves. |
| Surface a numerical breakdown as a distinct status, not a sentinel value. | The direct representation can lose definiteness silently; only an explicit failure signal makes the corruption observable. |
: Engineering rules of thumb for embeddable oracles, distilled from the implementation study of this section. {#tbl:rules_of_thumb}

## Ellipsoid and Interior-Point Methods: Companions, Not Competitors {#sec:compare}

The two methods are usually introduced as rivals, with the ellipsoid method cast
as the slower predecessor of the interior-point method. The framing is
historically accurate and practically misleading, because it compares the
methods only on the problems where both apply. This section states the
difference in their inputs, then reports what is observed when both are run on
the same three problems. The purpose of the experiment is to locate the boundary
between the methods, not to rank them.

### What Each Method Requires {#sec:compare_inputs}

An interior-point method consumes the problem data. The constraint functions,
their gradients, and their second-order information must be assembled
explicitly, a strictly feasible starting point must be found (or a phase-I
procedure must find one), and each iteration solves a linear system whose
structure determines the cost. Everything that makes the method strong follows
from this: it exploits sparsity, it admits warm starts when the data change
slightly, it scales near-linearly in the dimension, it reaches high accuracy,
and it returns a dual certificate.

The ellipsoid method consumes something weaker and something stronger. It needs
a separation oracle - a routine that, queried at a point, either certifies
membership or returns one violated constraint together with its gradient - and
it needs an ellipsoid that is known to contain the answer. It never enumerates
the constraints, never forms a linear system, and never differentiates the
model in bulk; it carries $O(n^2)$ state and performs $O(n^2)$ work per
iteration. In exchange its iteration count is a known function of the dimension
alone, roughly $2n\ln(1/\epsilon)$ in theory, so the budget is predictable
before the first cut is taken.

The requirements are complementary. Where the constraint family is finite,
explicit, and cheap to evaluate, the interior-point method has all the
information it needs and uses it far more efficiently. Where the family is
infinite, defined implicitly, or expensive to enumerate - a robust counterpart
indexed by a continuum of parameter values, the cycles of a large graph, a
matrix inequality that can only be queried at a point - the interior-point
method cannot assemble its data at all, whereas a separation oracle is a few
lines of code.

### The Cost Models Are Not Commensurable {#sec:compare_cost}

A wall-clock ratio is the wrong summary of the difference, because the two
methods are being charged for different things. The interior-point method is
charged for a small number of iterations whose cost is dominated by a linear
solve over the data; its runtime grows with the size of the data and only weakly
with the accuracy requested. The ellipsoid method is charged for a large number
of iterations whose count grows as $n^2$ and whose per-iteration cost grows as
$n^2$, but each iteration touches one constraint rather than all of them, so its
runtime is independent of the number of constraints. On a problem with many more
constraints than variables, the two counts move in opposite directions: the
cutting-plane method's work is fixed by the dimension, while the interior-point
method's work is fixed by the data, and no single ratio captures the trade-off.

The two methods also occupy different positions in a workflow. An interior-point
method is a solver; a cutting-plane method is a loop that consumes a solver-like
oracle, and that oracle may itself call an interior-point method on a small
subproblem. Sections @sec:robust, @sec:lmi, and @sec:discrete all instantiate
this pattern: the uncertainty maximization, the spectral factorization, and the
CSD quantization are local problems solved inside the oracle, while the global
optimization is the cutting-plane loop. The relationship is therefore closer to
composition than to competition.

### Three Problems, Both Methods {#sec:compare_experiment}

The three problems below all admit exact cuts, so that oracle quality does not
confound the comparison. In the measurements the interior-point solver is
reached through the CVXPY modeling layer with the CLARABEL conic solver, while
the interpreted and compiled cutting-plane implementations are the ellalgo and
ellalgo-cpp packages. The first problem is the Chebyshev center, the largest
Euclidean ball contained in a polyhedron
$$\mathcal{P} = \{\, x \in \mathbb{R}^n \mid a_i^\mathsf{T} x \le b_i, \; i = 1, \ldots, m \,\},$$
where the design variables $(x, r) \in \mathbb{R}^{n+1}$ jointly maximize the radius $r$ subject to the affine constraints
$$f_i(x, r) = a_i^\mathsf{T} x + \lVert a_i \rVert_2\, r - b_i \le 0, \qquad i = 1, \ldots, m.$$
Every constraint has the constant gradient $\partial f_i = (a_i, \lVert a_i \rVert_2)$, so a violated constraint yields an exact cut and no oracle error enters the comparison; this is the classical Chebyshev-center example of Section 8.5.1 in [@boyd2009convex]. The second problem is the minimum-eigenvalue problem for an affine matrix pencil subject to box constraints,
$$
\begin{array}{ll}
  \text{minimize} & \gamma, \\
  \text{subject to} & A(x) \preceq \gamma\, I, \qquad -1 \le x_i \le 1, \; i = 1, \ldots, n,
\end{array}
$$
with $A(x) = A_0 + x_1 A_1 + \cdots + x_n A_n$; equivalently $F(x,\gamma) = \gamma\, I - A(x) \succeq 0$, so the Cholesky witness described in @sec:lmi supplies the cut. The third problem is the lowpass filter design of @sec:fir_example, where the two-sided magnitude constraints $L^2(\omega) \le R(\omega) \le U^2(\omega)$ on the passband are exploited as parallel cuts. The first two are prototypical of the convex formulations that interior-point methods [@boyd2009convex] handle with near-linear scaling; the third is representative of the filter-design applications that motivated the spectral formulation of [@wu1999fir], and it is also the case in which the number of constraints grows with the dimension, so the comparison again has a structural component.

All measurements were taken single-threaded on the same x86-64 workstation
(13th-generation Intel Core i9-13900H). The compiled implementation was built
with GCC 15 in release mode ($-O3$, default architecture target; host-native
tuning is available as an option but was not enabled), with no hand-written SIMD
and no explicit blocking, so any vectorization in the loops is the compiler's
automatic choice. The Rust measurements quoted in @tbl:stable_ratio used
`cargo build --release` at the default optimization level with a generic
target CPU. The Python implementation ran under CPython with NumPy, whose
matrix-vector products use the bundled BLAS. CLARABEL was invoked with
tolerances matched to the ellipsoid's, every configuration was timed over
repeated, alternating runs and summarized by the median, and both solutions were
scored by their maximum constraint violation and objective gap, so that
comparable accuracy is demonstrated rather than assumed.

| Problem | $n$ | Interior point (s) | Python (s) | C++ (s) |
|:----------------|----:|-------------------:|-----------:|--------:|
| Chebyshev center | 5 | 0.0580 | 0.0619 | 0.000548 |
| Chebyshev center | 10 | 0.0785 | 0.2305 | 0.002348 |
| Chebyshev center | 15 | 0.1365 | 0.5001 | 0.007284 |
| Chebyshev center | 20 | 0.1571 | 1.2116 | 0.015754 |
| Chebyshev center | 30 | 0.2543 | 2.3567 | 0.060679 |
| Minimum eigenvalue | 5 | 0.0316 | 0.1122 | 0.000587 |
| Minimum eigenvalue | 8 | 0.0182 | 0.2664 | 0.001433 |
| Minimum eigenvalue | 12 | 0.0201 | 0.5480 | 0.004078 |
| Minimum eigenvalue | 16 | 0.0208 | 1.1686 | 0.008815 |
| Minimum eigenvalue | 20 | 0.0258 | 0.5061 | 0.029870 |
| Lowpass design | 24 | 0.092 | 2.567 | 0.049 |
| Lowpass design | 32 | 0.135 | 4.402 | 0.109 |
| Lowpass design | 48 | 0.446 | 3.433 | 0.117 |
| Lowpass design | 64 | 0.910 | 2.629 | 0.097 |
| Lowpass design | 80 | 3.473 | 4.277 | 0.191 |
: Wall-clock time of the three methods on the same machine and the same problems; the Chebyshev polyhedron has $70$ constraints, the lowpass problem uses $m = 15n$ frequency samples. Values are medians of repeated alternating runs. {#tbl:cross_language}

Three observations follow from @tbl:cross_language. First, the ranking depends
on the problem class and not on the method alone: the compiled cutting-plane
implementation is faster than the interior-point solver at every dimension of
the Chebyshev center and at every filter length, while the interior-point solver
overtakes it on the minimum-eigenvalue problem near $n = 20$, where the
iteration count grows and the matrix block is small enough that the solver's
per-iteration advantage tells. Second, the language in which the method is
expressed is a first-order effect. The interpreted implementation is between
$20$ and $190$ times slower than the compiled one on identical problems, which
is enough to reverse the ranking even when the compiled method wins by more than
an order of magnitude; a comparison drawn across languages therefore measures
the interpreter as much as the algorithm. Third, the solutions agree. On the
Chebyshev center the interior-point solver produced $r^\star = 0.397723$ and both
cutting-plane implementations $r^\star = 0.397715$, a relative difference of
$2\times 10^{-5}$, with the largest constraint violation at the level of the
floating-point tolerance; on the lowpass problem the achieved stopband gains
agree within half a decibel. The agreement is not merely numerical but
structural, a consequence of the affine formulation in which every violated
constraint gives a perfect cut.

The iteration counts tell the complementary story. For the Chebyshev center the
ellipsoid method required $1{,}854$ iterations where the interior-point solver
required about ten, and the compiled implementation was nevertheless faster,
which locates the advantage in the per-iteration constant rather than in the
iteration count. Across the three experiments the measured iteration count grows
quadratically with the dimension, $N \approx 15\,n^2$, so the total cost is set
jointly by that count and by the quadratic per-iteration work. That is the price
of never touching the constraint set as a whole, and it is the reason the method
is recommended for moderate dimension rather than as a general replacement.

### Division of Labour {#sec:compare_rules}

@tbl:division_of_labour states the boundary in operational terms.

| Situation | Ellipsoid / cutting plane | Interior point |
|:--------------------------|:----------------------------|:--------------------------|
| constraints only via an oracle | required (only option) | data cannot be assembled |
| infinite constraint family | required | only after discretization |
| explicit, few, cheap constraints | works, wastes structure | preferred |
| design dimension large | iteration count $\sim n^2$ | near-linear |
| sparse, large data | cannot exploit sparsity | preferred |
| repeated solves, data changing | restart from containing body | warm start |
| very high accuracy required | bounded by budget and drift | preferred |
| quantized design variables | oracle projects, no branching | branch and bound |
| embeddable solver | a few hundred lines | full solver stack |
| infeasibility certificate | ellipsoid collapses; cuts certify | dual certificate |
: Division of labour between the two methods. The rows are properties of the problem instance and of the deployment, not of the algorithms in the abstract. {#tbl:division_of_labour}

The table should be read as composition rather than as partition, because the
two methods are frequently used together in one pipeline. Four patterns recur.

- **Oracle outside, solver inside.** The cutting-plane loop runs in the
  moderate-dimensional design space, and each oracle call solves a small, fully
  explicit convex subproblem - the worst-case scenario over the uncertainty set
  (@sec:robust), the spectral factorization of an autocorrelation (@sec:fir_example),
  or the projection of a point onto the admissible discrete set (@sec:discrete).
  The inner problem is exactly the kind that an interior-point method handles
  well, and its small size keeps the oracle cheap.

- **Interior point inside the convex-concave procedure.** Each surrogate of
  @sec:ccp is a convex problem with LMI constraints. When the matrix family is
  explicit the surrogate should be handed to an interior-point solver; the
  ellipsoid oracle is the fallback for the case in which the family is available
  only through a factorization query.

- **Relaxed bound outside, quantized design inside.** The continuous relaxation
  gives a lower bound and a starting point, and the discrete oracle of
  @sec:discrete produces the deliverable with a feasibility certificate at the
  sampled resolution. Neither stage replaces the other: the relaxation cannot
  certify the quantized design, and the discrete loop cannot prove optimality.

- **Cut generator for a modeling layer.** The oracle can be run only to produce
  cuts, which are then accumulated and handed to an interior-point or simplex
  solver over the relaxed region - the analytic-center and Kelley cutting-plane
  patterns. The ellipsoid is then replaced by the solver's own feasible region,
  and the two methods merge into a single algorithm.

One qualification is worth stating, because it affects how the oracle side of
these patterns should be maintained. The authoring of a separation oracle is no
longer the barrier it once was: given a problem statement, a modern language
model can draft the oracle together with its subgradient and its cut. What such
assistance does not remove is the need to verify the oracle. The method is only
as sound as the oracle it queries; an oracle that returns an invalid cut or a
wrong subgradient yields a wrong answer, and the failure is invisible in the
iteration count. The effort therefore shifts from writing the oracle to testing
it, by checking cut validity on known points, certifying feasibility
independently, and comparing the subgradient against the analytic one. In the
reference implementation these checks are packaged as reusable helpers, so that
an oracle can be validated independently of the solver that consumes it.

Two caveats bound the conclusions of this section. The comparison sets a
research-grade implementation against a mature solver stack that has benefited
from years of tuning, code generation, and sparse linear algebra, none of which
the cutting-plane implementations have received; and the interior-point path
admits warm starts, whereas the ellipsoid method restarts from a containing
body. In the experiments the initial ellipsoid is the ball of radius
$R = \sqrt{n+1} + 1$ centered at the origin, that is $Q = I$ and $\kappa = R^2$
in the split representation of @sec:search_space; the radius grows only as
$\sqrt{n}$, so the initialization is inexpensive, but it must be chosen
conservatively, since an initial ellipsoid that fails to contain the feasible
set invalidates the method. The runtimes are indicative wall-clock measurements
from the authors' implementations and are intended to display trends rather than
portable constants.

## Numerical Experiments {#sec:numerics}

The measurements below are indicative results from the authors'
implementations on the workstation described in @sec:compare_experiment; they
display orders of magnitude rather than portable constants.

### Cut Geometry: Parallel Versus Serial {#sec:num_parallel}

A lowpass design with two-sided magnitude constraints can be solved either with
one cut per violated sample or with the parallel cut that consumes the pair of
bounds at once. Both reach the same specification; the difference is in the
number of iterations and in the cost of each.

| Variant | Time (ns) |
|:----------------|-----------:|
| single cut | 627,743,505 |
| parallel cut | 30,497,546 |
: Parallel-cut speedup on a lowpass FIR design on the same problem: about $20\times$. The elapsed times correspond to about $0.63$ s and $0.030$ s. {#tbl:parallel_bench}

### Representation: Direct Versus Factorized {#sec:num_stable}

The direct and the factorized (stable) ellipsoid agree to machine precision,
and their iteration counts differ only marginally:

| Case | Direct | Stable | $\lVert x_{\mathrm{D}}-x_{\mathrm{S}}\rVert_\infty$ |
|:--|--:|--:|--:|
| Profit, $n=2$ | 83 | 83 | $<10^{-6}$ |
| Robust profit, $n=2$ | 90 | 90 | $<10^{-6}$ |
| Lowpass-32, parallel | 26,027 | 26,125 | $<10^{-6}$ |
| Lowpass-32, serial | 40,740 | 40,621 | $<10^{-6}$ |
| Lowpass-48 | 35,014 | 35,098 | $<10^{-6}$ |
| Lowpass-64 | 27,805 | 27,926 | $<10^{-6}$ |
: Direct versus factorized (stable) ellipsoid on representative problems; the last column is the distance between the two returned centers. {#tbl:stable_iters}

The relative cost of the stable form, the ratio of stable to direct
per-iteration time, is close to one in compiled code and grows only in an
interpreted implementation:

| Dimension $n$ | Python | C++ | Rust |
|--:|--:|--:|--:|
| 16 | 11.1 | 1.07 | 1.55 |
| 32 | 37.6 | 1.19 | 1.86 |
| 64 | 122.3 | 1.38 | 2.01 |
| 128 | -- | 1.07 | 0.90 |
| 256 | -- | 1.12 | 0.77 |
: Stable-to-direct per-iteration ratio on synthetic random cuts; a value below $1.0$ means the stable form is faster. {#tbl:stable_ratio}

The ratio in @tbl:stable_ratio is the quantity that decides where the
factorized representation belongs. In compiled code the triangular sweeps run as
unrolled scalar loops and the ratio stays close to one - at $n = 128$ and
$n = 256$ the stable form is in fact faster, because its arithmetic touches only
the factors and not the full matrix. In the interpreted implementation the same
sweeps are Python-level loops over individual entries, and the ratio grows to
$122$ at $n = 64$, an order of magnitude that no constant-factor tuning can
recover. The conclusion is not that the factorized form is slower, but that an
unvectorized translation of a scalar algorithm measures the interpreter rather
than the algorithm. This is the same effect that separates the two ellipsoid
columns of @tbl:cross_language, and it is why the guidance of
@tbl:rules_of_thumb distinguishes compiled from interpreted deployment.

## Discrete Optimization {#sec:discrete}

Many engineering problems, such as digital circuit sizing, can be formulated through convex or geometric programming. However, in ASIC design, there is frequently a limited number of cell types to select from in the cell library. This means that some design variables are discrete. Mapping the design variables to integers yields a mixed-integer convex programming (MICP) formulation.

What are the issues with existing methods? They are primarily based on relaxation. The more relaxed solution is used as the lower bound, and then the branch-and-bound method is applied to find the discrete optimal solution. The branch-and-bound method, however, does not exploit the convexity of the problem. What if only constraints regarding discrete data could be evaluated?

Typically, a relaxed (convex) optimum is computed first, and a discrete solution is then obtained by an exhaustive neighborhood search. However, tight constraints can cause a significant difference between the discrete and relaxed continuous optimal solutions. Enumerating the discrete domains can be challenging.

Consider:

$$
\begin{array}{ll}
        \text{minimize} & f_0(x), \\
        \text{subject to}    & f_j(x) \le 0, \; \forall j=1,2,\ldots, \\
                             & x \in \mathbb{D},
  \end{array}
$$

where $f_0(x)$ and $f_j(x)$ are "convex". Note that some design variables are discrete. The oracle looks for a discrete solution $x_d$ near $x_c$ and cuts with:
$$ g^\mathsf{T} (x - x_d) + \beta \le 0, \beta \ge 0, g \neq 0. $$
Note that the cut may be a shallow cut.
Use as many different cuts as possible in each iteration, for example by evaluating the constraints round-robin.

### Discrete oracle internals {#sec:discrete_oracle}

The construction of the discrete oracle expands the brief description above. The oracle is queried at a continuous center $x_c$, the current autocorrelation. It differs from the continuous oracle in four respects.

**Mapping the center to the nearest discrete coefficient vector.** The constraints do not act on the coefficients directly but through the autocorrelation, so the oracle first computes the continuous factor $\mathbf{h} = S(x_c)$ and then replaces every coefficient by its nearest CSD-representable value under the non-zero digit budget,
$$ h_{\mathrm{csd}}[k] = \mathrm{csd}(h[k], \mathrm{nnz}). $$
The proximity is measured in absolute value over the discrete set of canonical signed-digit numbers whose non-zero signed digit count is at most $\mathrm{nnz}$. Because the coupling between coefficients is mediated by the autocorrelation, the coordinate-wise nearest vector need not be nearest in the induced response metric; the oracle therefore treats the result as a candidate and admits it only after exact evaluation.

**The non-zero digit budget.** The budget $\mathrm{nnz}$ bounds the number of non-zero signed digits per coefficient and is, up to common sub-expressions, the number of adders per tap. Values between three and five are typical. Enlarging the budget enlarges the discrete feasible set and therefore improves the attainable magnitude response at the price of additional hardware; shrinking it to one or two digits renders many otherwise realizable filters infeasible at the required precision. The budget is a design constraint rather than a numerical parameter.

**Exact re-evaluation of the candidate.** The quantized autocorrelation is recomputed by the exact convolution $\mathbf{r}_{\mathrm{csd}} = S^{-1}(\mathbf{h}_{\mathrm{csd}})$, and the magnitude constraints are tested against $\mathbf{r}_{\mathrm{csd}}$ rather than against $x_c$. The optimizer thus receives cuts that are derived from a genuinely realizable design, so that a feasible point corresponds to a CSD coefficient vector whose sampled response satisfies the specification. This is the essential difference from quantizing a finished solution.

**Cut classification and the retry mechanism.** The evaluated candidate is classified as feasible, in which case the best-so-far value is improved and a central cut is taken; as violated, in which case a deep cut is taken from the gradient at $\mathbf{r}_{\mathrm{csd}}$; or as ineffective, in which case the cut does not shrink the ellipsoid. The last case is peculiar to the discrete setting: because the set of admissible points is finite, several consecutive centers can map to the same CSD pattern, producing a cut parallel to an earlier one that removes no new volume. When this occurs the oracle retries, perturbing the quantization decision or re-deriving the pattern from the updated center, for a bounded number of attempts $M$, taken as fifteen in the reference implementation. If the retries are exhausted the iteration is abandoned and the ellipsoid is shrunk by the last useful cut. The retry loop is also the mechanism for handling an infeasible discrete subproblem: when no CSD vector satisfies the sampled constraints, the procedure reports the best available continuous point and the discrete feasible set is deemed empty at the current resolution.

Algorithm \ref{alg:discrete_retry} states the loop explicitly. Each attempt either certifies the
candidate, returns a cut from a sample that earlier attempts did not visit, or is
rejected; the attempt index is part of the state, so an attempt that reproduces
an earlier pattern is not repeated within the same iteration.

```{=latex}
\begin{algorithm}[t]
\caption{Discrete oracle: bounded retry at one query point}
\label{alg:discrete_retry}
\begin{algorithmic}[1]
\Require center $x_c$, best value $\gamma$, digit budget $\mathrm{nnz}$, attempt cap $M$
\Ensure ``improved'' with $\gamma'$, a cut $(g, \beta)$, or ``no effect''
\State $h \gets S(x_c)$ \Comment{continuous coefficients at the center}
\State initialise the set of visited patterns $\mathcal{V} \gets \emptyset$
\For{$\ell = 0$ \textbf{to} $M-1$}
    \State $h_{\mathrm{csd}} \gets \textsc{Quantize}(h, \mathrm{nnz}, \ell)$ \Comment{perturbation indexed by $\ell$}
    \If{$h_{\mathrm{csd}} \in \mathcal{V}$} \textbf{continue} \EndIf
    \State $\mathcal{V} \gets \mathcal{V} \cup \{h_{\mathrm{csd}}\}$
    \State $r_{\mathrm{csd}} \gets S^{-1}(h_{\mathrm{csd}})$
    \State evaluate $R_{\mathrm{csd}}$ on the sampling grid of $c_{\mathrm{disc}}N$ points
    \If{$R_{\mathrm{csd}}$ violates a sample}
        \State \Return deep cut $(g, \beta)$ from the first violated sample
    \ElsIf{$\max_\omega R_{\mathrm{csd}} < \gamma$}
        \State \Return ``improved'' with $\gamma' = \max_\omega R_{\mathrm{csd}}$, central cut
    \EndIf
\EndFor
\State \Return ``no effect'' \Comment{cut removes no volume; driver shrinks by the last cut}
\end{algorithmic}
\end{algorithm}
```

**Bounded retries do not endanger termination.** The retry loop is a heuristic
in the choice of the cut, not in the acceptance of a point, and the distinction
matters for the analysis. Every cut that the oracle does return is derived from
an exactly evaluated discrete design, so a feasible iterate is feasible for the
true constraints and the returned objective value is attained; no invalid cut
can be produced. The retries therefore affect only the progress per iteration.
Let $V_0$ and $V_{\min}$ be the initial and the terminating ellipsoid volume and
$K = 2n\ln(V_0/V_{\min})$ the number of productive cuts that the volume bound of
@sec:cut_params permits. Each productive iteration is preceded by at most $M$
unproductive oracle calls, and the outer driver charges every call, productive
or not, to its iteration budget, so the total number of oracle calls is at most
$(M+1)K$; the driver stops when the ellipsoid is exhausted, when the stall guard
of @sec:termination fires, or when the iteration cap is reached. Since the size
measure $\kappa\omega$ is non-increasing under every cut, an unproductive call
cannot enlarge the search space and the loop cannot cycle indefinitely.

Two caveats keep this statement honest. First, it bounds the work, not the
quality: the discrete problem is non-convex, and the method returns the best
discrete design encountered, which need not be the discrete optimum. Second, the
bound is on the iteration count; a shallow cut, which the discrete oracle
produces whenever the nearest admissible point is far from the center, reduces
the volume by less than the central-cut factor, so the constant in $K$ is
pessimistic in practice and the observed counts exceed it.

**Pitfall: the discretization artifact.** The oracle certifies feasibility only at the finite sampling grid of $m = c_{\mathrm{disc}} N$ frequencies, where $c_{\mathrm{disc}}$ is the sampling factor. Between consecutive samples the squared magnitude can dip below the lower bound even though the design passes at every sample. This is a discretization artifact, the familiar consequence of replacing a semi-infinite constraint by finitely many samples, and it is not an error in the discrete optimization. Its size is governed by the sampling density: $R$ is a trigonometric polynomial of degree $N-1$ whose derivative is bounded by $2\sum_k k\,\lvert r_k \rvert$, so on a uniform grid of spacing $\Delta$ the response between two samples departs from the sampled values by at most $\Delta \sum_k k\,\lvert r_k \rvert$. Halving $\Delta$ halves the worst-case dip, which is exactly what raising the sampling factor from fifteen to thirty does. The artifact is handled by raising the factor when the constraints are tight, and by re-checking the final design on a finer grid. The fine-grid check is advisory, because the optimizer never certified that resolution.

### Discrete optimization versus quantize-after {#sec:discrete_vs_quantize}

The discrete constraint can be treated in two ways, and the contrast exposes why embedding it in the oracle is preferable for tight specifications.

**Formulation for the quantize-after approach.** The continuous problem
$$ \begin{array}{ll} \text{minimize} & \displaystyle \max_{\omega} R(\omega) \\[2pt] \text{subject to} & L^2(\omega) \le R(\omega) \le U^2(\omega), \quad \forall \omega \in [0,\pi], \\[2pt] & \mathbf{r} \in \mathbb{R}^{N}, \end{array} $$
is solved first, and the discrete constraint is imposed afterwards by
$$ \mathbf{h} = S(\mathbf{r}^\star), \qquad h_{\mathrm{csd}}[k] = \mathrm{csd}(h[k], \mathrm{nnz}). $$
The constraint is absent from the optimization; it acts only on the returned solution.

**Formulation for the discrete optimization approach.** The admissible set is restricted to the autocorrelations that are realizable from CSD coefficients,
$$ \begin{array}{ll} \text{minimize} & \displaystyle \max_{\omega} R_{\mathrm{csd}}(\omega) \\[2pt] \text{subject to} & L^2(\omega) \le R_{\mathrm{csd}}(\omega) \le U^2(\omega), \quad \forall \omega \in [0,\pi], \\[2pt] & \mathbf{r} \in \mathcal{Q}, \end{array} $$
where
$$ \mathcal{Q} = \{\, S^{-1}(\mathbf{h}_{\mathrm{csd}}) \mid h_{\mathrm{csd}}[k] \in \mathrm{CSD}(\mathrm{nnz}) \,\} $$
and $R_{\mathrm{csd}}$ is the squared magnitude of the filter whose coefficients are $\mathbf{h}_{\mathrm{csd}}$. The constraint is enforced inside the oracle, which projects each queried continuous point into $\mathcal{Q}$ before evaluating the sampled constraints.

The two approaches compare as follows.

| Aspect | Quantize-after | Discrete optimization |
|:--|:--|:--|
| Constraint handling | after optimization | inside the oracle |
| Search domain | $\mathbb{R}^{N}$ | $\mathcal{Q}$ |
| Returned solution | continuous $\mathbf{r}^\star$, then rounded | quantized $\mathbf{r}_{\mathrm{csd}}$ |
| Specification guarantee | none | at the sampled frequencies |
| Cost per design | single pass | multiple passes with retries |
| Convergence | faster | slower by roughly a factor of two |
| Appropriate use | exploration, loose tolerances | production, tight specifications |

**Why quantize-after fails.** At the relaxed optimum the active magnitude constraints are saturated, so the optimum lies on the boundary of the feasible set. The composite map that rounds a coefficient vector and returns its autocorrelation, $S^{-1} \circ \mathrm{csd} \circ S$, is neither a projection onto the feasible set nor exact; it perturbs the autocorrelation by an amount governed by the coefficient quantization step and by the round-trip error of spectral factorization. Because the relaxed optimum is on the boundary, even this perturbation can push part of the passband below $L^2$, so the rounded filter can violate the specification substantially rather than marginally. When the transition band is narrow the constraints are necessarily tight, and the naive procedure frequently returns an infeasible design. The relaxed optimum violates the quantization constraint in the precise sense that it was never asked to respect it, and the post hoc rounding is not the projection that would repair the omission.

**Choice of approach.** Quantize-after is appropriate for quick feasibility studies, for loose tolerances, and as a warm start for the discrete stage, provided the result is verified afterwards. Discrete optimization is appropriate for production integrated circuits and field-programmable gate arrays, where compliance must be guaranteed at the sampling resolution, and for tight passband specifications, where it should be combined with an enlarged sampling factor. A practical workflow may use the first to obtain a starting point and the second to obtain the deliverable.

### Example: Multiplierless FIR Filter Design

However, there are still many filter design problems that are non-convex, such as multiplierless FIR filter design problems. Note that in [@fig:fir-strctr], each coefficient associated with a multiplier unit makes the filter power-hungry, especially in _application specific integrated circuits_ (ASIC). If each coefficient is quantized and represented as a sum of signed powers of two (SPT), a multiplierless filter can be implemented. Such coefficients are uniquely represented by a canonical signed-digit (CSD) code with a minimum number of non-zero digits [@george1960csd]. This confines multiplication to additions and shifts. For example, $0.40625 = 13/32 = 2^{-1} - 2^{-3} + 2^{-5}$, so the multiplier can be replaced by three shifters and two adders at much lower cost. However, the coefficient quantization constraint is non-convex, making the convex optimization algorithm not directly applicable. A similar case is the consideration of the finite word-length effect [@lim1982finite].

Attracted by the benefits of this "multiplier-free" approach, many efforts have been devoted to its design techniques. For general problems, integer programming (e.g. [@kodek1980design; @lim1982finite; @lim1983fir; @lim1999signed]) can be implemented to achieve the optimal solution. However, its computational cost is prohibitive. Other heuristics, such as genetic algorithms [@xu1995design] and dynamic-programming methods [@chen1999trellis], are likewise inefficient. If the quantization constraint is the only non-convex constraint in the design problem, a lower bound can be efficiently obtained by solving the relaxed problem [@davidson2010enriching]. Then to make the solution feasible, it can be rounded to the nearest CSD code or used as a starting point of a local search algorithm to obtain a better solution [@kodek1981comparison]. However, neither method guarantees the feasibility of the final solution. Besides, the local search problem remains non-convex. Therefore, the adopted algorithm may also be inefficient, such as branch-and-bound in [@kodek1981comparison].

![The quantized counterpart of @fig:lowpass: (a) impulse response with every coefficient replaced by the nearest canonical-signed-digit number with four non-zero digits, and (b) the resulting magnitude response (dashed) against the continuous design (solid). The passband is unchanged to the resolution of the plot; the stopband peak degrades from $-52.4$ dB to $-52.2$ dB, and the design remains feasible at the sampled frequencies. Regenerated by `figs/lowpass_design.py`.](ellipsoid.files/csdlowpass.pdf){#fig:csdlowpass width="100%"}

For a specification as loose as this one - a transition band of $0.08\pi$ on a
$48$-tap filter - the quantized design of @fig:csdlowpass is nearly
indistinguishable from its continuous counterpart, because the coefficients are
small and four digits resolve them well. This is the regime in which the
quantize-after of @sec:discrete_vs_quantize works, and the figure shows why the
procedure is worth trying before the discrete oracle is invoked. The regime in
which it fails is the one with a narrow transition band and a tight passband
tolerance, where the relaxed optimum saturates the bounds and a rounding step of
any size violates them.

#### Verification methodology {#sec:verification}

Because the quantized design is the deliverable, verification should be conducted on the artifact that the hardware realizes, and at the resolution at which feasibility was certified.

**Verify the exact quantized strings, not the floating-point values.** The numerical coefficients returned by the optimizer are produced by spectral factorization and, if the continuous values are inspected, by a further quantization; they therefore carry the round-trip error of $S$ and $S^{-1}$ and can even be quantized twice. A CSD string, by contrast, maps losslessly to a dyadic rational, so reconstructing each coefficient from its string and evaluating the response reproduces exactly what the hardware computes, free of the factorization round trip. A specification check performed on floating-point values can therefore report a failure that the implemented filter does not exhibit, and is a false negative rather than evidence of a defective design.

**Use a dual-resolution check.** The magnitude response should be evaluated on the oracle grid of $m = c_{\mathrm{disc}} N$ frequencies, which is the resolution at which feasibility was certified and is authoritative for the acceptance decision, and also on a much finer grid as an advisory diagnostic. A dip on the fine grid, occurring between oracle samples, is a discretization artifact rather than a contradiction of the guarantee, and it signals that the sampling factor should be increased. A conservative workflow certifies on the oracle grid, inspects the fine grid, and raises the sampling factor when the fine-grid margin is small. As complementary checks, each quantized coefficient should respect the non-zero digit budget, and the spectral energy of the quantized response should be consistent with $r[0]$.

## Concluding Remarks

While the ellipsoid method may be perceived as slower than interior-point methods for solving convex problems, that perception comes from comparing the two on the narrow class of problems where both are applicable, and it says nothing about the class where only one is. The method's distinct advantage is that it never needs the constraint set as a whole: a separation oracle suffices, so constraint families that are large, infinite, or available only through a factorization query are within reach. Techniques like parallel cuts and careful implementations have narrowed the gap on the problems the two methods share, and have made the method a valuable tool in the optimization landscape. The right reading is not that one method displaces the other but that each is the natural instrument for a different kind of input; the division of labour is summarised in @tbl:division_of_labour, and the pipelines of @sec:compare_rules routinely use both.

The advantages above come with limitations that the preceding sections establish and that a prospective user should weigh. The method cannot exploit sparsity in the problem data, so any structural efficiency must be supplied by the separation oracle, and its iteration budget of order $n^2$ means that interior-point methods scale better as the number of design variables grows (@sec:compare). The comparison in @sec:compare is itself a research-grade implementation set against a mature solver stack: the interior-point path admits warm starts, whereas the ellipsoid method restarts from a containing body, and the per-iteration overhead of an interpreted environment can reverse the ranking even when the compiled method is faster; the stopping criteria are now matched and the two solutions are scored for equal accuracy, but the comparison remains sensitive to the language of expression. What the comparison supports is a division of labour (@tbl:division_of_labour) rather than a ranking: the two methods consume different inputs, and the right question is whether the constraints can be assembled, not which method is faster on the problems where both apply.

Numerical robustness is not automatic either: the direct matrix representation can lose positive definiteness silently, which motivates the factorized variant of @sec:stable_ellipsoid; an absolute stopping threshold on a scale-dependent quantity must be paired with the stall guard of @sec:termination; and a triangular factor must be inverted by triangular back-substitution rather than a general symmetric routine (@sec:ccp). Each of these is now backed by an explicit mechanism: an opt-in definiteness check that reports a distinct failure status, a stall guard enabled by default, and reusable helpers for verifying an oracle. The oracle frameworks carry approximation risks of their own, and the survey now classifies them rather than merely listing them. The residual curvature of affine arithmetic (@sec:affine_error) is one-sided: it can reject a point that the true model accepts, but it cannot certify a violation, so the oracle always re-evaluates exactly and the error costs iterations rather than correctness. The retry loop of the discrete oracle (@sec:discrete_oracle) is bounded and cannot prevent termination, but it bounds the work and not the quality, since the discrete problem is non-convex. A hard trust region in the convex-concave procedure (@sec:ccp) can introduce a bias that does not vanish with the sample size, which is why the surrogate is left unconstrained. These are the price of a solver that applies where interior-point methods cannot, and they are the reason its practical viability rests on compiled execution, floating-point discipline, and domain-specific oracle engineering.

One qualification tempers the last of these. The separation oracle is usually the entry barrier, and with capable language-model assistance the authoring of one is no longer the obstacle it once was. Verification is not delegated so easily: the method is only as sound as the oracle it queries, and an invalid cut or a wrong subgradient returns a wrong answer without any signal in the iteration count. The user's effort shifts from writing the oracle to testing it, a real reduction that nevertheless leaves the domain knowledge, and the responsibility for correctness, where it was.

```{=latex}
\let\origsection\section % siamltex \appendix redefines \section
\appendix
```

## Cholesky Decomposition and the $LDL^\mathsf{T}$ Witness {#sec:appendix_cholesky}

The Cholesky decomposition algorithm is a method used in linear algebra to decompose a Hermitian, positive-definite matrix into the product of a lower triangular matrix and its conjugate transpose.

The Cholesky decomposition of a Hermitian positive-definite matrix $A$ is a unique decomposition where $A$ = $L L^*$, with $L$ being a lower triangular matrix containing real and positive diagonal entries, and $L^*$ representing the conjugate transpose of $L$. Every real-valued symmetric positive definite matrix and every Hermitian positive definite matrix admits a Cholesky decomposition.

If $A$ is a real matrix that is symmetric and positive-definite, it can be decomposed as $A = L L^T$. Here, $L$ represents a real lower triangular matrix with positive diagonal entries.

The Cholesky and $LDL^\mathsf{T}$ decompositions are matrix decomposition methods utilized in linear algebra for disparate purposes, exhibiting distinctive properties.

The Cholesky decomposition is a method for decomposing a Hermitian, positive-definite matrix into the product of a lower triangular matrix and its conjugate transpose. The Cholesky decomposition is typically a faster and more numerically stable method than the $LDL^\mathsf{T}$ decomposition. Nevertheless, the input matrix must be positive definite for this to be effective.

The $LDL^\mathsf{T}$ decomposition factors a symmetric matrix into a unit lower triangular matrix, a diagonal matrix, and the transpose of the lower triangular matrix. Because it avoids the square roots of Cholesky, it can be faster, and when a symmetric indefinite factorization with $2 \times 2$ pivots is used it also handles matrices that are not positive definite.

$$
\begin{aligned}
\mathbf{A} = \mathbf{LDL}^\mathsf{T} & =
\begin{pmatrix} 1 & 0 & 0 \\
   L_{21} & 1 & 0 \\
   L_{31} & L_{32} & 1\\
\end{pmatrix}
\begin{pmatrix} D_1 & 0 & 0 \\
   0 & D_2 & 0 \\
   0 & 0 & D_3\\
\end{pmatrix}
\begin{pmatrix} 1 & L_{21} & L_{31} \\
   0 & 1 & L_{32} \\
   0 & 0 & 1\\
\end{pmatrix} \\
& = \begin{pmatrix} D_1 & &(\mathrm{symmetric}) \\
   L_{21}D_1 & L_{21}^2D_1 + D_2& \\
   L_{31}D_1 & L_{31}L_{21}D_{1}+L_{32}D_2 & L_{31}^2D_1 + L_{32}^2D_2+D_3.
\end{pmatrix}.
\end{aligned}
$$

If $A$ is real, the following recursive relations apply for the entries of $D$ and $L$:

$$D_{j} = A_{jj} - \sum_{k=1}^{j-1} L_{jk} L_{jk}^* D_k, $$

$$
L_{ij} = \frac{1}{D_j} \left( A_{ij} - \sum_{k=1}^{j-1} L_{ik} L_{jk}^* D_k \right) \quad \text{for } i>j.
$$

Once more, the pattern of access enables the entire computation to be performed in-place.

The Cholesky or $LDL^\mathsf{T}$ decomposition can be computed using either row-based or column-based methods:

- Column-Based: In this approach, the computation is conducted in a column-wise manner. The inner loops calculate the current column using a matrix-vector product that accumulates the effects of previous columns.

- Row-Based: In this approach, the calculations are conducted row by row. The inner loops are responsible for computing the current row, which is achieved by solving a triangular system involving previous rows.

The selection of each outer loop index results in a unique Cholesky algorithm, named after the portion of the matrix updated by the fundamental operation within the inner loops. The choice between a row-based or column-based method depends on the specific requirements of the problem, as well as the system properties, such as memory layout and access patterns. The row-based decomposition with lazy evaluation allows the cutting-plane construction to be completed in $O(p^3)$. This allows for the effective implementation of oracles.

The Cholesky decomposition provides a witness vector that certifies a matrix is not positive definite. If a matrix fails the Cholesky decomposition, it is not positive definite.
During the decomposition process, the diagonal of the lower triangular matrix should be calculated by finding the square root of a value, denoted as $x$. If $x$ is less than zero, this indicates that the matrix is not positive definite. This failure serves as evidence that the matrix in question is not positive definite.

In the event that the Cholesky decomposition is unsuccessful due to a negative diagonal element, this indicates that the leading principal submatrix up to that point is not positive definite. The confirming vector is a standard basis vector with a 1 in the position of the failed diagonal element and zeros elsewhere; sandwiching it between the original matrix and its transpose yields a negative value, which certifies that the matrix is not positive definite.

The oracle should perform a _row-based_ Cholesky decomposition such that $F(x_0) = R^\mathsf{T} R$. The notation $A_{:p,:p}$ is used to denote a submatrix $A(1:p, 1:p) \in \mathbb{R}^{p\times p}$. If the Cholesky decomposition fails at row $p$, there exists a vector $e_p$, defined as $(0, 0, \ldots, 0, 1)^\mathsf{T} \in \mathbb{R}^p$. This can be expressed as follows:

- $v = R_{:p,:p}^{-1} e_p$, and
- $v^\mathsf{T} F_{:p,:p}(x_0) v < 0$.

The cut $(g, \beta)$ is then given by the following equation:

$$(-v^\mathsf{T} \partial F_{:p,:p}(x_0) v, -v^\mathsf{T} F_{:p,:p}(x_0) v).$$

```{=latex}
\begin{algorithm}[t]
\caption{Row-based Cholesky witness for an LMI oracle}
\begin{algorithmic}[1]
\Require symmetric $F(x_0) \in \mathbb{R}^{n \times n}$
\Ensure ``PD'', or a witness $v$ with $v^\mathsf{T} F v < 0$
\For{$i = 1$ \textbf{to} $n$}
    \For{$j = 1$ \textbf{to} $i$}
        \State $d \gets F_{ij} - \sum_{k<j} L_{ik} L_{jk} D_k$
        \If{$i = j$}
            \State $D_i \gets d$
        \Else
            \State $L_{ij} \gets d/D_j$
        \EndIf
    \EndFor
    \If{$D_i \le 0$}
        \State $p \gets i$;\quad $v \gets R_{:p,:p}^{-1} e_p$
        \State \Return ``not PD'', $v$
    \EndIf
\EndFor
\State \Return ``PD''
\end{algorithmic}
\end{algorithm}
```

```{=latex}
\let\section\origsection % restore so \section*{References} is not an empty "Appendix B."
```

## References {-}

\
