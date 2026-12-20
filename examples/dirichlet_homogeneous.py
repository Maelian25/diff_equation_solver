"""
Author: Maëlian Vuillemenot
Description: Convergence study for the homogeneous Dirichlet problem
             (-Delta v = 2 sin(x) sin(y) on [0, 2*pi]^2, v = 0 on boundary).
Usage: uv run python examples/dirichlet_homogeneous.py [--show] [--no-save]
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
sys.path.insert(0, os.path.join(ROOT_DIR, "Dirichlet"))

from Dirichlet.main import solve


def exact_solution(x, y):
    return math.sin(x) * math.sin(y)


def rhs_func(x, y):
    return 2.0 * math.sin(x) * math.sin(y)


def V_case(X, Y):
    V = np.zeros((len(X), len(Y)))
    for i in range(len(X)):
        for j in range(len(Y)):
            V[i, j] = exact_solution(X[i], Y[j])
    return V


def F_case(X, Y):
    F = np.zeros((len(X), len(Y)))
    for i in range(len(X)):
        for j in range(len(Y)):
            F[i, j] = rhs_func(X[i], Y[j])
    return F


def zero_boundary(X, Y):
    return np.zeros((len(X), len(Y)))


def main(save=True, show=False):
    n_values = list(range(10, 101, 2))
    sample_n = {10, 20, 40, 80, 100}

    log_dx = []
    log_err = []
    min_eig_P = []
    min_eig_Q = []

    start = time.time()
    for n in n_values:
        s = solve(n, n, F_func=F_case, edge_conditions_func=zero_boundary)
        X, Y = s["X"], s["Y"]
        max_err = np.max(np.abs(s["Solution"] - V_case(X, Y)))
        log_err.append(np.log(max_err + 1e-7))
        dx = X[1] - X[0]
        log_dx.append(np.log(dx))
        min_eig_P.append(np.min(np.abs(s["eigen_values_P"])))
        min_eig_Q.append(np.min(np.abs(s["eigen_values_Q"])))

        if n in sample_n:
            print(
                f"n = {n:3d}, dx = {dx:.6f}, "
                f"E_max = {max_err:.6e}, max|R| = {np.max(np.abs(s['residual'])):.3e}"
            )

    end = time.time()
    slope, intercept = np.polyfit(log_dx, log_err, 1)
    print(f"Estimated convergence order: {slope:.4f} ({slope:.2f})")
    print(f"Elapsed time ({len(n_values)} meshes): {end - start:.2f} s")

    k_plot = 80
    s_plot = solve(k_plot, k_plot, F_func=F_case, edge_conditions_func=zero_boundary)
    V_plot = V_case(s_plot["X"], s_plot["Y"])
    err_plot = np.abs(s_plot["Solution"] - V_plot)
    print(f"Validation n = m = {k_plot}: max|U - V| = {err_plot.max():.6e}")
    print(f"max |R|: {np.max(np.abs(s_plot['residual'])):.6e}")

    if not save and not show:
        return

    out_dir = os.path.join(ROOT_DIR, "results")
    if save:
        os.makedirs(out_dir, exist_ok=True)
    prefix = "dirichlet_homogeneous"

    # Linear regression on log(E) vs log(dx)
    y_reg = slope * np.array(log_dx) + intercept
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(log_dx, log_err, "bo-", markersize=4.5, linewidth=1.2, label="Measured error")
    ax.plot(log_dx, y_reg, "r--", linewidth=1.6, label=f"Linear fit (slope p = {slope:.2f})")
    ax.set_xlabel(r"$\ln(\Delta x)$")
    ax.set_ylabel(r"$\ln(E)$")
    ax.set_title("Homogeneous Dirichlet: convergence order")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_convergence.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    # Smallest eigenvalue magnitude
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(n_values, min_eig_P, "ro-", markersize=4.5, linewidth=1.2, label=r"$\min |\lambda^x|$")
    ax.plot(n_values, min_eig_Q, "g^--", markersize=4.0, linewidth=1.2, label=r"$\min |\lambda^y|$")
    ax.set_xlabel("Mesh size n = m")
    ax.set_ylabel("Smallest eigenvalue magnitude")
    ax.set_title("Homogeneous Dirichlet: smallest eigenvalue")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_min_eigenvalue.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    # 3D solution and error map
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
    ax2.set_title(r"Exact solution $\sin(x)\sin(y)$")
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
        description="Homogeneous Dirichlet problem: -Delta v = 2 sin(x) sin(y)."
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save figures.")
    parser.add_argument("--show", action="store_true", help="Display figures on screen.")
    args = parser.parse_args()
    main(save=not args.no_save, show=args.show)
