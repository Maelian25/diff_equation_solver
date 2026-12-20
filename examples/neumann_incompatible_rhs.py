"""
Author: Maëlian Vuillemenot
Description: Demonstrates the silent failure mode of the Neumann solver when the
             compatibility condition (zero-mean RHS) is violated:
             Delta v = 2 - 2 cos(x) cos(y), i.e., -Delta v = 2 cos(x) cos(y) - 2.
Usage: uv run python examples/neumann_incompatible_rhs.py [--show] [--no-save]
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

from Neumann.main import solve


def compatible_solution(x, y):
    # Solution of the compatible problem -Delta v = 2 cos(x) cos(y)
    return math.cos(x) * math.cos(y)


def incompatible_rhs(x, y):
    return 2.0 * math.cos(x) * math.cos(y) - 2.0


def V_ref(X, Y):
    V = np.zeros((len(X), len(Y)))
    for i in range(len(X)):
        for j in range(len(Y)):
            V[i, j] = compatible_solution(X[i], Y[j])
    return V


def F_incompat(X, Y):
    F = np.zeros((len(X), len(Y)))
    for i in range(len(X)):
        for j in range(len(Y)):
            F[i, j] = incompatible_rhs(X[i], Y[j])
    return F


def main(save=True, show=False):
    n_ref = 20
    s_20 = solve(n_ref, n_ref, F_func=F_incompat)
    U_20 = s_20["Solution"]
    V_20 = V_ref(s_20["X"], s_20["Y"])
    diff_20 = np.abs(U_20 - V_20)
    R_20 = s_20["residual"]

    print(f"=== Incompatible RHS test (n = m = {n_ref}) ===")
    print(f"max |U - cos(x)cos(y)| : {diff_20.max():.6e}")
    print(f"max |R|                : {np.max(np.abs(R_20)):.6e}")
    print(f"mean R                 : {np.mean(R_20):.6e}")

    n_values = list(range(10, 101, 2))
    sample_n = {10, 20, 40, 80, 100}
    log_dx = []
    log_diff = []

    start = time.time()
    for n in n_values:
        s = solve(n, n, F_func=F_incompat)
        X, Y = s["X"], s["Y"]
        max_diff = np.max(np.abs(s["Solution"] - V_ref(X, Y)))
        log_diff.append(np.log(max_diff + 1e-7))
        dx = X[1] - X[0]
        log_dx.append(np.log(dx))
        if n in sample_n:
            print(
                f"n = {n:3d}, dx = {dx:.6f}, "
                f"max|U - cos(x)cos(y)| = {max_diff:.6e}, "
                f"mean(R) = {np.mean(s['residual']):.6f}"
            )

    end = time.time()
    slope, intercept = np.polyfit(log_dx, log_diff, 1)
    print(f"Slope vs compatible reference: {slope:.4f} ({slope:.2f})")
    print(f"Elapsed time ({len(n_values)} meshes): {end - start:.2f} s")

    if not save and not show:
        return

    out_dir = os.path.join(ROOT_DIR, "results")
    if save:
        os.makedirs(out_dir, exist_ok=True)
    prefix = "neumann_incompatible_rhs"

    y_reg = slope * np.array(log_dx) + intercept
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(log_dx, log_diff, "bo-", markersize=4.5, linewidth=1.2, label="Diff to cos(x)cos(y)")
    ax.plot(log_dx, y_reg, "r--", linewidth=1.6, label=f"Linear fit (slope p = {slope:.2f})")
    ax.set_xlabel(r"$\ln(\Delta x)$")
    ax.set_ylabel(r"$\ln(\max |U - \cos(x)\cos(y)|)$")
    ax.set_title("Neumann incompatible RHS: convergence to compatible component")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(out_dir, f"{prefix}_convergence.pdf"), format="pdf")
    if not show:
        plt.close(fig)

    XX, YY = np.meshgrid(s_20["X"], s_20["Y"], indexing="ij")
    fig = plt.figure(figsize=(15.5, 4.8))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    surf1 = ax1.plot_surface(XX, YY, U_20, cmap="viridis")
    ax1.set_title(f"Computed U (n = m = {n_ref})")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("u(x, y)")
    fig.colorbar(surf1, ax=ax1, shrink=0.6, pad=0.12)

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    surf2 = ax2.plot_surface(XX, YY, V_20, cmap="viridis")
    ax2.set_title(r"Compatible ref. $\cos(x)\cos(y)$")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_zlabel("v(x, y)")
    fig.colorbar(surf2, ax=ax2, shrink=0.6, pad=0.12)

    ax3 = fig.add_subplot(1, 3, 3)
    cf = ax3.contourf(XX, YY, diff_20, levels=30, cmap="magma")
    ax3.set_title(f"|U - ref| (max = {diff_20.max():.2e}, mean R = {np.mean(R_20):.2f})")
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
        description="Neumann problem with incompatible (non-zero-mean) RHS."
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save figures.")
    parser.add_argument("--show", action="store_true", help="Display figures on screen.")
    args = parser.parse_args()
    main(save=not args.no_save, show=args.show)
