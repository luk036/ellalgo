# 🫒 ellalgo

> Ellipsoid Method in Python

## Quick Start

### Installation

```bash
pip install ellalgo
```

Or install from source:

```bash
git clone https://github.com/luk036/ellalgo.git
cd ellalgo
pip install -e .
```

### Basic Usage

```python
import numpy as np
from ellalgo import Ell, cutting_plane_feas
from ellalgo.oracles.lmi_oracle import LMIOracle

# Define LMI constraint: B - F1*x1 - F2*x2 >= 0
B = np.array([[2.0, 0.0], [0.0, 1.0]])
F1 = np.array([[1.0, 0.0], [0.0, 0.0]])
F2 = np.array([[0.0, 0.0], [0.0, 1.0]])

# Create oracle
omega = LMIOracle([F1, F2], B)

# Initialize ellipsoid search space
space = Ell(1.0, np.array([0.0, 0.0]))

# Run cutting plane algorithm
x_best, iter_info = cutting_plane_feas(omega, space)

print(f"Solution: {x_best}")
print(f"Iterations: {iter_info}")
```

### Linear Programming Example

The library can also solve a linear program of the form

$$
\min_x\; c^T x \quad \text{subject to} \quad A x \le b
$$

by supplying an oracle that returns a feasibility cut for a violated constraint
and an optimality cut for the objective. Note that `cutting_plane_optim`
maximizes a value, so the oracle maximizes `-c^T x`:

```python
import numpy as np
from ellalgo import Ell, cutting_plane_optim

A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
b = np.array([3.0, 2.0, 2.0, 0.0, 0.0])
c = np.array([-1.0, -1.0])  # minimize -x1 - x2 (maximize x1 + x2)


class LPOracle:
    """Oracle for min c^T x subject to A x <= b."""

    def assess_optim(self, x, gamma):
        # Feasibility: return a cut for the most violated constraint.
        violations = A @ x - b
        idx = int(np.argmax(violations))
        if violations[idx] > 0.0:
            return (A[idx], violations[idx]), None

        # Optimality: value = -c^T x is the quantity being maximized.
        value = -float(c @ x)
        if value > gamma:
            return (c, 0.0), value  # new best value
        return (c, gamma - value), None  # optimality cut


space = Ell(10.0, np.array([0.0, 0.0]))
x_best, gamma, niter = cutting_plane_optim(
    LPOracle(), space, float("-inf")
)
print("x* =", x_best)
print("min c^T x =", c @ x_best)
```

The returned point satisfies the constraints approximately, with the optimal
objective value equal to `-gamma` (about `-3.0` in this example).

### Core Concepts

**Ellipsoid**: A geometric search space represented by a center and shape matrix.

**Oracle**: A function that assesses feasibility/optimality and returns cuts (hyperplanes that separate feasible from infeasible regions).

**Cutting Plane Method**: An iterative optimization algorithm that uses cuts to progressively narrow the search space.

**Parallel Cut**: A pair of parallel hyperplanes used simultaneously to improve convergence.

## Contents

```{toctree}
:maxdepth: 2

Overview <readme>
Contributions & Help <contributing>
License <license>
Authors <authors>
Changelog <changelog>
Module Reference <api/modules>
Figures Demo <figures_demo>
```

## Indices and tables

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`

## Learn More

- [Presentation Slides](https://luk036.github.io/cvx)

[MyST]: https://myst-parser.readthedocs.io/en/latest/
