# 2D Differential Equation Solver

Python solver for 2D Poisson and Helmholtz equations on rectangular domains, using $Q_1$ finite elements and second-order centered finite differences with successive diagonalization. Supports homogeneous Neumann and Dirichlet boundary conditions.

## Project Structure

```text
diff_equation_solver/
├── Neumann/                         # Q1 FEM solver (homogeneous Neumann BCs)
│   ├── main.py                      # solve() + convergence study CLI
│   ├── mesh_generation.py           # 2D rectangular mesh generation and plotting
│   ├── matrix_creation.py           # Elementary 1D matrices a_hat and b_hat
│   ├── matrix_filler.py             # Block 2x2 assembly of Ax, Ay, Bx, By
│   └── utils.py                     # Matrix inversion, eigendecomposition, V, F
├── Dirichlet/                       # Same layout, adapted for Dirichlet BCs
├── examples/                        # Additional test cases and extensions
│   ├── dirichlet_homogeneous.py     # Zero-boundary test case: sin(x)sin(y)
│   ├── neumann_incompatible_rhs.py  # Non-zero-mean RHS diagnostic
│   ├── neumann_nonuniform_mesh.py   # Polynomial non-uniform mesh vs uniform
│   ├── dirichlet_helmholtz.py       # Helmholtz equation: -Delta u + alpha * u = f
│   └── finite_differences_comparison.py  # 2nd-order FD vs Q1 FEM
├── pyproject.toml
└── uv.lock
```

## Method Summary

On a tensor-product rectangular mesh, the 2D system splits into four 1D matrices ($A^x, B^x, A^y, B^y$):

1. Assemble $A^x, A^y$ and $B^x, B^y$ from elementary matrices $\hat{a} = \begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}$ and $\hat{b} = \begin{pmatrix} 1/3 & 1/6 \\ 1/6 & 1/3 \end{pmatrix}$.
2. Compute $\tilde{A}^x = (B^x)^{-1} A^x$ and $\tilde{A}^y = (B^y)^{-1} A^y$ (restricted to interior nodes `1:-1` for Dirichlet BCs).
3. Diagonalize: $\tilde{A}^x = P \Lambda^x P^{-1}$ and $\tilde{A}^y = Q \Lambda^y Q^{-1}$.
4. Solve in the modal basis: $\hat{U}_{ij} = \hat{F}_{ij} / (\lambda_i^x + \lambda_j^y)$ (in the Neumann case, the constant mode with $|\lambda| \le 10^{-7}$ is set to $0$).
5. Transform back: $U = P \hat{U} Q^T$.

Error is measured in the discrete infinity norm: $E = \max_{i,j} |U_{ij} - V_{ij}|$.

## Installation

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/) (or `pip` with `numpy` and `matplotlib`).

```bash
git clone https://github.com/Maelian25/diff_equation_solver.git
cd diff_equation_solver
uv sync
```

## Usage

### Core Solvers (`Neumann/` and `Dirichlet/`)

Available flags:
- `-pb <name>`: filename prefix for saved plots
- `-s`: save generated PDF plots to `results/`

```bash
cd Dirichlet   # or cd Neumann
uv run python main.py -pb dirichlet_demo -s
```

By default, `main.py` sweeps $n = m$ from `10` to `100` in steps of `2` (46 meshes), prints the estimated convergence order, and generates three plots in `results/`:

| File | Description |
|---|---|
| `{name}_linear_regression_plot.pdf` | $\ln(E)$ vs $\ln(\Delta x)$ with linear fit |
| `{name}_min_eigen_value_graph.pdf` | Smallest eigenvalue magnitude of $\tilde{A}^x$ and $\tilde{A}^y$ |
| `{name}_solution_plot.pdf` | Numerical solution, exact solution, and absolute error map ($n = m = 80$) |

### Examples (`examples/`)

Each script supports `--show` (display plots interactively) and `--no-save` (skip writing PDFs to `results/`):

```bash
uv run python examples/dirichlet_homogeneous.py --no-save
uv run python examples/neumann_nonuniform_mesh.py
uv run python examples/dirichlet_helmholtz.py
uv run python examples/finite_differences_comparison.py
```

## Notes

- `matrix_creation.py` prints the shape of `a_hat` and `b_hat` on import.
- Eigendecomposition uses `numpy.linalg.eig` and keeps the real part to remove small imaginary rounding errors.
