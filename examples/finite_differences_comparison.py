"""
Author: Maëlian Vuillemenot
Description: Compares 2nd-order centered finite differences against Q1 finite elements
             for the Dirichlet problem -Delta v = 2 cos(x) cos(y) on [0, 2*pi]^2.
Usage: uv run python examples/finite_differences_comparison.py [--show] [--no-save]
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

from Dirichlet.main import solve as solve_fem_dirichlet
from Dirichlet.mesh_generation import mesh_generation
from Dirichlet.utils import F, V, diag_M, edge_conditions, matrix_invert


def fill_A(X):
    """Build the 1D centered second-derivative finite-difference matrix."""
    N = len(X)
    h = X[1] - X[0]
    inv_h2 = 1.0 / (h * h)

    A = np.zeros((N, N))
    for i in range(N):
        A[i, i] = 2.0 * inv_h2
        if i > 0:
            A[i, i - 1] = -inv_h2
        if i < N - 1:
            A[i, i + 1] = -inv_h2
    return A


def fill_B(X):
    """Identity mass matrix for finite differences."""
    return np.eye(len(X))


def solve_fd_dirichlet(n, m, F_func=F, edge_conditions_func=edge_conditions):
    """Solve -Delta u = f with 2nd-order centered FD and successive diagonalization."""
    X, Y = mesh_generation(n, m, plot=False)
    edge_con = edge_conditions_func(X, Y)

    Ax = fill_A(X)
    Ay = fill_A(Y)
    Bx = fill_B(X)
    By = fill_B(Y)

    # Since Bx = By = I, restrict directly to interior nodes
    Ax_int = Ax[1:-1, 1:-1]
    Ay_int = Ay[1:-1, 1:-1]

    eigen_values_P, P = diag_M(Ax_int)
    eigen_values_Q, Q = diag_M(Ay_int)

    P_inv = matrix_invert(P)
    Q_inv = matrix_invert(Q)

    F_mat = F_func(X, Y)
    F_new = F_mat - (Ax @ edge_con @ By.T + Bx @ edge_con @ Ay.T)
    F_new = F_new[1:-1, 1:-1]

    F_hat = P_inv @ F_new @ Q_inv.T

    U_hat = np.zeros_like(F_hat)
    for i in range(F_hat.shape[0]):
        for j in range(F_hat.shape[1]):
            U_hat[i, j] = F_hat[i, j] / (eigen_values_P[i] + eigen_values_Q[j])

    U = edge_con.copy()
    U[1:-1, 1:-1] = P @ U_hat @ Q.T

    U_int = U[1:-1, 1:-1]
    R = Ax_int @ U_int + U_int @ Ay_int.T - F_new

    return {
        "Solution": U,
        "X": X,
        "Y": Y,
        "eigen_values_P": eigen_values_P,
        "eigen_values_Q": eigen_values_Q,
        "residual": R,
    }


def main(save=True, show=False):
    n_values = list(range(10, 101, 2))
    sample_n = {10, 20, 40, 80, 100}

    log_dx = []
    log_e_fd = []
    log_e_fem = []
    min_eig_P_fd = []
    min_eig_Q_fd = []
    min_eig_P_fem = []

    start = time.time()
    for n in n_values:
        s_fd = solve_fd_dirichlet(n, n)
        s_fem = solve_fem_dirichlet(n, n)
        X, Y = s_fd["X"], s_fd["Y"]
        V_exact = V(X, Y)

        err_fd = np.max(np.abs(s_fd["Solution"] - V_exact))
        err_fem = np.max(np.abs(s_fem["Solution"] - V_exact))
        dx = X[1] - X[0]

        log_dx.append(np.log(dx))
        log_e_fd.append(np.log(err_fd + 1e-7))
        log_e_fem.append(np.log(err_fem + 1e-7))
        min_eig_P_fd.append(np.min(np.abs(s_fd["eigen_values_P"])))
        min_eig_Q_fd.append(np.min(np.abs(s_fd["eigen_values_Q"])))
        min_eig_P_fem.append(np.min(np.abs(s_fem["eigen_values_P"])))

        if n in sample_n:
            print(
                f"n = {n:3d}, dx = {dx:.6f} | "
                f"E_FD = {err_fd:.6e} (max|R|={np.max(np.abs(s_fd['residual'])):.2e}) | "
                f"E_FEM = {err_fem:.6e} | ratio E_FD/E_FEM = {err_fd / err_fem:.3f}"
            )

    end = time.time()
    slope_fd, intercept_fd = np.polyfit(log_dx, log_e_fd, 1)
    slope_fem, _ = np.polyfit(log_dx, log_e_fem, 1)
    print(f"Estimated order: FD = {slope_fd:.4f} ({slope_fd:.2f}), FEM = {slope_fem:.4f} ({slope_fem:.2f})")
    print(f"Elapsed time ({len(n_values)} meshes, FD + FEM): {end - start:.2f} s")

    k_plot = 80
    s_plot = solve_fd_dirichlet(k_plot, k_plot)
    V_plot = V(s_plot["X"], s_plot["Y"])
    err_plot = np.abs(s_plot["Solution"] - V_plot)
    print(f"Validation FD n = m = {k_plot}: max|U - V| = {err_plot.max():.6e}")
    print(f"max |R|: {np.max(np.abs(s_plot['residual'])):.6e}")

    if not save and not show:
        return

    out_dir = os.path.join(ROOT_DIR, "results")
    if save:
        os.makedirs(out_dir, exist_ok=True)
    prefix = "fd_vs_fem"

    y_reg_fd = slope_fd * np.array(log_dx) + intercept_fd
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(
        log_dx, log_e_fd, "bo-", markersize=5.2, markerfacecolor="none", linewidth=1.3, label="Finite differences (order 2)"
    )
    ax.plot(log_dx, log_e_fem, "g^:", markersize=4.0, linewidth=1.2, label="Q1 finite elements")
    ax.plot(log_dx, y_reg_fd, "r--", linewidth=1.6, label=f"FD linear fit (slope p = {slope_fd:.2f})")
    ax.set_xlabel(r"$\ln(\Delta x)$")
    ax.set_ylabel(r"$\ln(E)$")
    ax.set_title("FD vs Q1 FEM: convergence comparison")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_convergence.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(n_values, min_eig_P_fd, "ro-", markersize=4.5, linewidth=1.2, label=r"$\min |\lambda^x|$ FD")
    ax.plot(n_values, min_eig_Q_fd, "g^--", markersize=4.0, linewidth=1.2, label=r"$\min |\lambda^y|$ FD")
    ax.plot(n_values, min_eig_P_fem, "bs:", markersize=3.2, linewidth=1.1, label=r"$\min |\lambda^x|$ FEM")
    ax.set_xlabel("Mesh size n = m")
    ax.set_ylabel("Smallest eigenvalue magnitude")
    ax.set_title("FD vs Q1 FEM: smallest eigenvalue")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_min_eigenvalue.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    XX, YY = np.meshgrid(s_plot["X"], s_plot["Y"], indexing="ij")
    fig = plt.figure(figsize=(15.5, 4.8))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    surf1 = ax1.plot_surface(XX, YY, s_plot["Solution"], cmap="viridis")
    ax1.set_title(f"FD numerical solution (n = m = {k_plot})")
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
        description="Compare 2nd-order finite differences with Q1 finite elements."
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save figures.")
    parser.add_argument("--show", action="store_true", help="Display figures on screen.")
    args = parser.parse_args()
    main(save=not args.no_save, show=args.show)
