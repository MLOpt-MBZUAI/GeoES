"""GeoES on PCA over the Grassmann manifold: minimize f(U) = -1 - ||V^T U||_F^2 / 2 for a fixed subspace V.

    python -m pca.grassmann

Prints the median subspace error f(U) + 2 with 20000 and 1 + 20 d evaluations, where d = 2 (N - 2).
"""
import argparse

import numpy as np

from geoes import Grassmann, geoes


def solve(n, run, step):
    """Return the final errors for both budgets."""
    rng = np.random.default_rng([n, run])
    target, x = (np.linalg.qr(rng.standard_normal((n, 2)))[0] for _ in range(2))
    d = Grassmann.dim(x)

    def f(u):
        return -1 - 0.5 * np.sum((target.T @ u) ** 2)

    return [geoes(f, Grassmann, x, 1 / np.sqrt(d), 2.0, budget, rng, step)[1] + 2 for budget in (20000, 1 + 20 * d)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200, 500, 1000, 2500, 5000, 10000])
    p.add_argument("--step", choices=("gaussian", "spherical"), default="gaussian")
    p.add_argument("--runs", type=int, default=10)
    args = p.parse_args()
    for n in args.sizes:
        fixed, scaled = np.median([solve(n, r, args.step) for r in range(args.runs)], axis=0)
        print(f"N = {n}: error = {fixed:.5f} (20000 evaluations), {scaled:.5f} (1 + 20 d evaluations)", flush=True)


if __name__ == "__main__":
    main()
