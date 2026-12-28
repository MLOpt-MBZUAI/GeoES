"""GeoES on smooth sparse PCA: minimize f(x) = -||A^T x||^2 + sum_i sqrt(x_i^2 + 0.001) over the unit sphere.

    python -m pca.smooth

Prints the average gradient norm over 1000 iterations, weighted by the step sizes sigma_k. The gradient is used only for
this average.
"""
import argparse

import numpy as np

from geoes import Sphere, geoes


def solve(n, run, step):
    """Return the weighted average gradient norm."""
    rng = np.random.default_rng([n, run])
    a = rng.standard_normal((n, 5))
    x = rng.standard_normal(n)
    x /= np.linalg.norm(x)
    total = np.zeros(2)

    def f(x):
        return np.sum(np.sqrt(x * x + 1e-3)) - np.sum((a.T @ x) ** 2)

    def record(sigma, x):
        gradient = Sphere.project(x, x / np.sqrt(x * x + 1e-3) - 2 * a @ (a.T @ x))
        total[:] += sigma * np.linalg.norm(gradient), sigma

    geoes(f, Sphere, x, 1.5 / np.sqrt(n - 1), 2.0, 1001, rng, step, record)
    return total[0] / total[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100, 200])
    p.add_argument("--step", choices=("gaussian", "spherical"), default="gaussian")
    p.add_argument("--runs", type=int, default=10)
    args = p.parse_args()
    for n in args.sizes:
        print(f"n = {n}: average gradient norm = {np.mean([solve(n, r, args.step) for r in range(args.runs)]):.3f}", flush=True)


if __name__ == "__main__":
    main()
