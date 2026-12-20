"""
Author: Maëlian Vuillemenot
Description: Utilities for the Neumann solver: matrix inversion, A_tilde computation,
             eigendecomposition, exact solution, and right-hand side (cos(x)*cos(y)).
Usage: Imported by Neumann/main.py and scripts in examples/.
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
