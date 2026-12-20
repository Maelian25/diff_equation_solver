"""
Author: Maëlian Vuillemenot
Description: 2D Cartesian rectangular mesh generation and plotting.
Usage: Imported by Dirichlet/main.py and scripts in examples/.
"""

import numpy as np
import math
from matplotlib import pyplot as plt


# Generate a 2D rectangular mesh
def mesh_generation(n, m, interval=[2 * math.pi, 2 * math.pi], plot=False):
    # n: number of intervals along x; m: number of intervals along y
    evenly_spaced = m == n

    Lx = interval[0]  # domain length along x
    Ly = interval[1]  # domain length along y

    x_list = np.zeros(n + 1)
    y_list = np.zeros(m + 1)

    if evenly_spaced:
        m = n
        # When n == m, np.linspace suffices
        x_list = np.linspace(0, Lx, n + 1)  # node x-coordinates
        y_list = np.linspace(0, Ly, m + 1)  # node y-coordinates

    else:
        # Case n != m: step-by-step fill with delta_x and delta_y
        delta_x = Lx / n
        delta_y = Ly / m

        for i in range(n):
            x_list[i + 1] = x_list[i] + delta_x

        for j in range(m):
            y_list[j + 1] = y_list[j] + delta_y

    if plot:
        # Plot mesh nodes in red
        for i in range(n + 1):
            for j in range(m + 1):
                plt.plot(x_list[i], y_list[j], "ro")

        # Plot vertical and horizontal grid lines
        for i in range(n + 1):
            plt.plot([x_list[i], x_list[i]], [y_list[0], y_list[-1]], "b-")

        for j in range(m + 1):
            plt.plot([x_list[0], x_list[-1]], [y_list[j], y_list[j]], "b-")

        plt.title("Rectangular Mesh")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.axis("equal")

        plt.savefig("./results/new_mesh.pdf", format="pdf")

        plt.show()
    return x_list, y_list
