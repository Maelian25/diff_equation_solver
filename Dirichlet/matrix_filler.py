"""
Author: Maëlian Vuillemenot
Description: Block 2x2 assembly of the global 1D matrices Ax, Bx, Ay, and By.
Usage: Imported by Dirichlet/main.py and scripts in examples/.
"""

import numpy as np


# Assemble stiffness matrix along x (integral of d(phi)/dx)
def fill_Ax(X, a_hat):

    n = len(X)
    # Initialize global matrix of size (n+1) x (n+1)
    Ax = np.zeros((n, n))

    for k in range(n - 1):
        hk = X[k + 1] - X[k]
        # Scaling constant C_xk = 1 / h_k
        C_xk: float = 1.0 / hk
        # Add elementary 2x2 block along the diagonal
        Ax[k : k + 2, k : k + 2] += C_xk * a_hat

    return Ax


# Assemble mass matrix along x (integral of phi)
def fill_Bx(X, b_hat):

    n = len(X)
    # Initialize global matrix of size (n+1) x (n+1)
    Bx = np.zeros((n, n))

    for k in range(n - 1):
        # Loop over each mesh interval
        hk = X[k + 1] - X[k]
        # Scaling constant C_xk^{-1} = h_k
        C_xk: float = hk
        # Add elementary 2x2 block
        Bx[k : k + 2, k : k + 2] += C_xk * b_hat

    return Bx


# Assemble stiffness matrix along y (integral of d(phi)/dy)
def fill_Ay(Y, a_hat):

    m = len(Y)
    Ay = np.zeros((m, m))

    for k in range(m - 1):
        hk = Y[k + 1] - Y[k]
        C_yk: float = 1.0 / hk
        Ay[k : k + 2, k : k + 2] += C_yk * a_hat

    return Ay


# Assemble mass matrix along y (integral of phi)
def fill_By(Y, b_hat):

    m = len(Y)
    By = np.zeros((m, m))

    for k in range(m - 1):

        hk = Y[k + 1] - Y[k]

        C_yk: float = hk

        By[k : k + 2, k : k + 2] += C_yk * b_hat

    return By
