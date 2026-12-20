"""
Author: Maëlian Vuillemenot
Description: Q1 FEM Dirichlet solver extended to the Helmholtz equation
             -Delta u + alpha * u = f, validated on Delta v + 2v = 0 (alpha = -2)
             with v = cos(x) cos(y) on the boundary of [0, 2*pi]^2.
Usage: uv run python examples/dirichlet_helmholtz.py [--show] [--no-save]
"""

import argparse
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "Dirichlet"))

from Dirichlet.main import solve as solve_laplace_dirichlet
from Dirichlet.matrix_creation import a_hat, b_hat
from Dirichlet.matrix_filler import fill_Ax, fill_Ay, fill_Bx, fill_By
from Dirichlet.mesh_generation import mesh_generation
from Dirichlet.utils import F, M_tilde, V, diag_M, edge_conditions, matrix_invert


def F_zero(X, Y):
    return np.zeros((len(X), len(Y)))


def solve_helmholtz_dirichlet(
    n, m, alpha=-2.0, F_func=F_zero, edge_conditions_func=edge_conditions
):
    """Solve -Delta u + alpha * u = f with Dirichlet BCs via successive diagonalization."""
    X, Y = mesh_generation(n, m, plot=False)
    edge_con = edge_conditions_func(X, Y)

    Ax = fill_Ax(X, a_hat)
    Ay = fill_Ay(Y, a_hat)
    Bx = fill_Bx(X, b_hat)
    By = fill_By(Y, b_hat)

    Ax_tilde = M_tilde(A=Ax[1:-1, 1:-1], B=Bx[1:-1, 1:-1])
    Ay_tilde = M_tilde(A=Ay[1:-1, 1:-1], B=By[1:-1, 1:-1])

    eigen_values_P, P = diag_M(Ax_tilde)
    eigen_values_Q, Q = diag_M(Ay_tilde)

    P_inv = matrix_invert(P)
    Q_inv = matrix_invert(Q)

    F_mat = F_func(X, Y)
    F_new = Bx @ F_mat @ By.T - (
        Ax @ edge_con @ By.T + Bx @ edge_con @ Ay.T + alpha * Bx @ edge_con @ By.T
    )
    F_new = (
        matrix_invert(Bx[1:-1, 1:-1])
        @ F_new[1:-1, 1:-1]
        @ matrix_invert(By[1:-1, 1:-1]).T
    )

    F_hat = P_inv @ F_new @ Q_inv.T

    U_hat = np.zeros_like(F_hat)
    min_denom = float("inf")
    for i in range(F_hat.shape[0]):
        for j in range(F_hat.shape[1]):
            denom = eigen_values_P[i] + eigen_values_Q[j] + alpha
            if abs(denom) < min_denom:
                min_denom = abs(denom)
            if abs(denom) < 1e-12:
                raise ValueError(
                    f"Zero denominator for alpha={alpha} at mode ({i}, {j})"
                )
            U_hat[i, j] = F_hat[i, j] / denom

    U = edge_con.copy()
    U[1:-1, 1:-1] = P @ U_hat @ Q.T

    U_int = U[1:-1, 1:-1]
    R = Ax_tilde @ U_int + U_int @ Ay_tilde.T + alpha * U_int - F_new

    return {
        "Solution": U,
        "X": X,
        "Y": Y,
        "eigen_values_P": eigen_values_P,
        "eigen_values_Q": eigen_values_Q,
        "min_denom": min_denom,
        "residual": R,
    }


def main(save=True, show=False):
    # Sanity check: alpha = 0 must match the standard Dirichlet Laplace solver
    s_ref = solve_laplace_dirichlet(20, 20, F_func=F, edge_conditions_func=edge_conditions)
    s_zero = solve_helmholtz_dirichlet(
        20, 20, alpha=0.0, F_func=F, edge_conditions_func=edge_conditions
    )
    diff_alpha0 = np.max(np.abs(s_ref["Solution"] - s_zero["Solution"]))
    print(f"Check alpha = 0 (n = 20): max diff vs Laplace solver = {diff_alpha0:.2e}")

    alpha = -2.0
    n_values = list(range(10, 101, 2))
    sample_n = {10, 20, 40, 80, 100}

    log_dx = []
    log_err = []
    min_denom_evo = []

    start = time.time()
    for n in n_values:
        s = solve_helmholtz_dirichlet(n, n, alpha=alpha, F_func=F_zero)
        X, Y = s["X"], s["Y"]
        err = np.max(np.abs(s["Solution"] - V(X, Y)))
        log_err.append(np.log(err))
        dx = X[1] - X[0]
        log_dx.append(np.log(dx))
        min_denom_evo.append(s["min_denom"])

        if n in sample_n:
            print(
                f"n = {n:3d}, dx = {dx:.6f}, E_max = {err:.6e}, "
                f"min|lam_x+lam_y+alpha| = {s['min_denom']:.4e}, "
                f"max|R| = {np.max(np.abs(s['residual'])):.3e}"
            )

    end = time.time()
    slope, intercept = np.polyfit(log_dx, log_err, 1)
    print(f"Estimated convergence order (Helmholtz, alpha={alpha}): {slope:.4f} ({slope:.2f})")
    print(f"Elapsed time ({len(n_values)} meshes): {end - start:.2f} s")

    k_plot = 80
    s_plot = solve_helmholtz_dirichlet(k_plot, k_plot, alpha=alpha, F_func=F_zero)
    V_plot = V(s_plot["X"], s_plot["Y"])
    err_plot = np.abs(s_plot["Solution"] - V_plot)
    print(f"Validation n = m = {k_plot}: max|U - V| = {err_plot.max():.6e}")
    print(f"max |R|: {np.max(np.abs(s_plot['residual'])):.6e}")

    if not save and not show:
        return

    out_dir = os.path.join(ROOT_DIR, "results")
    if save:
        os.makedirs(out_dir, exist_ok=True)
    prefix = "dirichlet_helmholtz"

    y_reg = slope * np.array(log_dx) + intercept
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(log_dx, log_err, "bo-", markersize=4.5, linewidth=1.2, label="Measured error")
    ax.plot(log_dx, y_reg, "r--", linewidth=1.6, label=f"Linear fit (slope p = {slope:.2f})")
    ax.set_xlabel(r"$\ln(\Delta x)$")
    ax.set_ylabel(r"$\ln(E)$")
    ax.set_title(rf"Helmholtz Dirichlet ($\alpha = {alpha:g}$): convergence order")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_convergence.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(
        n_values,
        min_denom_evo,
        "ro-",
        markersize=4.5,
        linewidth=1.3,
        label=rf"$\min_{{i,j}} |\lambda_i^x + \lambda_j^y + \alpha|$ ($\alpha = {alpha:g}$)",
    )
    ax.set_xlabel("Mesh size n = m")
    ax.set_ylabel("Smallest denominator magnitude")
    ax.set_title(rf"Helmholtz Dirichlet: smallest modal denominator ($\alpha = {alpha:g}$)")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_min_denominator.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    XX, YY = np.meshgrid(s_plot["X"], s_plot["Y"], indexing="ij")
    fig = plt.figure(figsize=(15.5, 4.8))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    surf1 = ax1.plot_surface(XX, YY, s_plot["Solution"], cmap="viridis")
    ax1.set_title(f"Numerical solution (n = m = {k_plot})")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("u(x, y)")
    fig.colorbar(surf1, ax=ax1, shrink=0.6, pad=0.12)

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    surf2 = ax2.plot_surface(XX, YY, V_plot, cmap="viridis")
    ax2.set_title(r"Exact solution $\cos(x)\cos(y)$")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_zlabel("v(x, y)")
    fig.colorbar(surf2, ax=ax2, shrink=0.6, pad=0.12)

    ax3 = fig.add_subplot(1, 3, 3)
    cf = ax3.contourf(XX, YY, err_plot, levels=30, cmap="magma")
    ax3.set_title(f"|U - V| (max = {err_plot.max():.2e})")
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    ax3.set_aspect("equal")
    fig.colorbar(cf, ax=ax3)

    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_solution.pdf"), format="pdf")
        print(f"Saved figures to {out_dir} with prefix {prefix}_")
    if show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dirichlet Helmholtz solver: -Delta u + alpha * u = f."
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save figures.")
    parser.add_argument("--show", action="store_true", help="Display figures on screen.")
    args = parser.parse_args()
    main(save=not args.no_save, show=args.show)
