"""
Author: Maëlian Vuillemenot
Description: Q1 FEM Neumann solver on a non-uniform polynomial mesh (p = 1.5),
             compared against a uniform mesh on -Delta v = 2 cos(x) cos(y).
Usage: uv run python examples/neumann_nonuniform_mesh.py [--show] [--no-save]
"""

import argparse
import math
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "Neumann"))

from Neumann.matrix_creation import a_hat, b_hat
from Neumann.matrix_filler import fill_Ax, fill_Ay, fill_Bx, fill_By
from Neumann.mesh_generation import mesh_generation
from Neumann.utils import F, M_tilde, V, diag_M, matrix_invert


def mesh_polynomial(n, m, power=1.5, interval=(2 * math.pi, 2 * math.pi)):
    """Polynomial mesh x_i = Lx * (i / n)^power, refined near the origin."""
    Lx, Ly = interval[0], interval[1]
    X = np.array([Lx * ((i / n) ** power) for i in range(n + 1)])
    Y = np.array([Ly * ((j / m) ** power) for j in range(m + 1)])
    return X, Y


def solve_neumann_mesh(X, Y, F_func=F):
    """Same algorithm as Neumann/main.py, generalized to an arbitrary tensor grid (X, Y)."""
    Ax = fill_Ax(X, a_hat)
    Ay = fill_Ay(Y, a_hat)
    Bx = fill_Bx(X, b_hat)
    By = fill_By(Y, b_hat)

    Ax_tilde = M_tilde(A=Ax, B=Bx)
    Ay_tilde = M_tilde(A=Ay, B=By)

    eigen_values_P, P = diag_M(Ax_tilde)
    eigen_values_Q, Q = diag_M(Ay_tilde)

    P_inv = matrix_invert(P)
    Q_inv = matrix_invert(Q)

    F_mat = F_func(X, Y)
    F_hat = P_inv @ F_mat @ Q_inv.T

    # Zero out the constant mode (lambda_x = lambda_y = 0)
    U_hat = np.zeros_like(F_hat)
    for i in range(F_hat.shape[0]):
        for j in range(F_hat.shape[1]):
            if np.abs(eigen_values_P[i]) > 1e-7 or np.abs(eigen_values_Q[j]) > 1e-7:
                U_hat[i, j] = F_hat[i, j] / (eigen_values_P[i] + eigen_values_Q[j])

    U = P @ U_hat @ Q.T
    R = Ax_tilde @ U + U @ Ay_tilde.T - F_mat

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
    poly_power = 1.5

    log_n = []
    log_e_unif = []
    log_e_poly = []
    min_eig_P_poly = []
    min_eig_Q_poly = []

    start = time.time()
    for n in n_values:
        log_n.append(np.log(n))

        X_u, Y_u = mesh_generation(n, n, plot=False)
        s_u = solve_neumann_mesh(X_u, Y_u)
        err_u = np.max(np.abs(s_u["Solution"] - V(X_u, Y_u)))
        log_e_unif.append(np.log(err_u))

        X_p, Y_p = mesh_polynomial(n, n, power=poly_power)
        s_p = solve_neumann_mesh(X_p, Y_p)
        err_p = np.max(np.abs(s_p["Solution"] - V(X_p, Y_p)))
        log_e_poly.append(np.log(err_p))
        min_eig_P_poly.append(np.min(np.abs(s_p["eigen_values_P"])))
        min_eig_Q_poly.append(np.min(np.abs(s_p["eigen_values_Q"])))

        if n in sample_n:
            dx_p = np.diff(X_p)
            print(
                f"n = {n:3d} | E_unif = {err_u:.6e} | "
                f"E_poly = {err_p:.6e} (dx_min={dx_p.min():.4f}, dx_max={dx_p.max():.4f}, "
                f"max|R|={np.max(np.abs(s_p['residual'])):.2e})"
            )

    end = time.time()
    slope_u, _ = np.polyfit(log_n, log_e_unif, 1)
    slope_p, intercept_p = np.polyfit(log_n, log_e_poly, 1)
    print(
        f"Order in n: uniform = {-slope_u:.4f}, polynomial (p={poly_power}) = {-slope_p:.4f}"
    )
    print(f"Elapsed time ({len(n_values)} meshes x 2): {end - start:.2f} s")

    k_plot = 80
    X_plot, Y_plot = mesh_polynomial(k_plot, k_plot, power=poly_power)
    s_plot = solve_neumann_mesh(X_plot, Y_plot)
    V_plot = V(X_plot, Y_plot)
    err_plot = np.abs(s_plot["Solution"] - V_plot)
    print(f"Validation polynomial n = m = {k_plot}: max|U - V| = {err_plot.max():.6e}")

    if not save and not show:
        return

    out_dir = os.path.join(ROOT_DIR, "results")
    if save:
        os.makedirs(out_dir, exist_ok=True)
    prefix = "neumann_nonuniform"

    # Convergence plot: uniform vs polynomial + fit
    y_reg_p = slope_p * np.array(log_n) + intercept_p
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(log_n, log_e_unif, "k^-", markersize=4.0, linewidth=1.2, label="Uniform mesh")
    ax.plot(log_n, log_e_poly, "bo", markersize=4.5, label=f"Polynomial mesh (p = {poly_power})")
    ax.plot(log_n, y_reg_p, "r--", linewidth=1.6, label=f"Polynomial fit (slope {slope_p:.2f})")
    ax.set_xlabel(r"$\ln(n)$")
    ax.set_ylabel(r"$\ln(E)$")
    ax.set_title("Neumann solver: uniform vs non-uniform polynomial mesh")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_convergence.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    # Polynomial mesh visualization (n = m = 16)
    X_m, Y_m = mesh_polynomial(16, 16, power=poly_power)
    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    for i in range(len(X_m)):
        ax.plot([X_m[i], X_m[i]], [Y_m[0], Y_m[-1]], "b-", linewidth=0.7)
    for j in range(len(Y_m)):
        ax.plot([X_m[0], X_m[-1]], [Y_m[j], Y_m[j]], "b-", linewidth=0.7)
    for i in range(len(X_m)):
        ax.plot([X_m[i]] * len(Y_m), Y_m, "ro", markersize=2.5, label="Nodes" if i == 0 else None)
    ax.set_title(f"Polynomial non-uniform mesh (p = {poly_power}, n = m = 16)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_mesh.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    # 3D solution and error map
    XX, YY = np.meshgrid(X_plot, Y_plot, indexing="ij")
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
        description="Neumann Q1 FEM solver on a non-uniform polynomial mesh."
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save figures.")
    parser.add_argument("--show", action="store_true", help="Display figures on screen.")
    args = parser.parse_args()
    main(save=not args.no_save, show=args.show)
