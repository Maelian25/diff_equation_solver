"""
Author: Maëlian Vuillemenot
Description: Utilities for the Dirichlet solver: matrix inversion, A_tilde computation,
             eigendecomposition, right-hand side, and boundary conditions (cos(x)*cos(y)).
Usage: Imported by Dirichlet/main.py and scripts in examples/.
"""

import numpy as np
import math


def matrix_invert(M):
    # Invert matrix M (used for Bx, By, P, or Q)
    return np.linalg.inv(M)


def M_tilde(B, A):
    # Compute B^{-1} A along x or y
    b_inv = matrix_invert(B)
    return b_inv @ A


def diag_M(A, sort=False):
    # Eigendecomposition of A (unsorted by default)
    eigen_values, eigen_vectors = np.linalg.eig(A)

    # Keep the real part to discard small imaginary rounding artifacts
    eigen_values = np.real(eigen_values)
    eigen_vectors = np.real(eigen_vectors)

    # Optional sorting of eigenvalues and corresponding eigenvectors
    if sort:
        new_indexes = np.argsort(eigen_values)
        eigen_values = eigen_values[new_indexes]
        eigen_vectors = eigen_vectors[:, new_indexes]

    return eigen_values, eigen_vectors


def exact_solution(x, y):
    # Exact solution v(x, y) = cos(x) * cos(y)
    return math.cos(x) * math.cos(y)


def second_member(x, y):
    # Right-hand side f(x, y) = 2 * cos(x) * cos(y)
    return 2 * math.cos(x) * math.cos(y)


def V(X, Y):
    # Evaluate exact solution on grid (X, Y)
    V = np.zeros((len(X), len(Y)))
    for i in range(len(X)):
        for j in range(len(Y)):
            V[i][j] = exact_solution(X[i], Y[j])

    return V


def F(X, Y):
    # Evaluate right-hand side on grid (X, Y)
    F = np.zeros((len(X), len(Y)))
    for i in range(len(X)):
        for j in range(len(Y)):
            F[i][j] = second_member(X[i], Y[j])
    return F


def edge_conditions(
    X,
    Y,
):
    # Dirichlet boundary conditions on all four edges of the domain
    left_lim, right_lim = X[0], X[-1]
    down_lim, up_lim = Y[0], Y[-1]

    sol = np.zeros((len(X), len(Y)))

    sol[:, 0] = np.cos(X) * np.cos(down_lim)
    sol[:, -1] = np.cos(X) * np.cos(up_lim)

    sol[0, :] = np.cos(left_lim) * np.cos(Y)
    sol[-1, :] = np.cos(right_lim) * np.cos(Y)

    return sol
