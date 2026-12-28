"""GeoES on sparse PCA over the unit sphere: minimize f(x) = -||A^T x||^2 + ||x||_1 with a Gaussian n x 5 matrix A.

    python -m pca.sparse                                         # n in {25, 50, 100, 200, 500}, R = 1
    python -m pca.sparse --sizes 500 --radius 0.25 0.5 1 2 inf   # truncation radius
"""
import argparse
import time

import numpy as np

from geoes import Sphere, geoes


def generator(*key):
    seed = np.random.SeedSequence((20260727, *key)).generate_state(1, dtype=np.uint32)[0]
    return np.random.default_rng(int(seed))


def solve(n, run, radius, evaluations):
    """Return the final objective, the running time, and the fraction of truncated proposals."""
    rng = generator(n, run, 31)
    a = rng.standard_normal((n, 5))
    x = rng.standard_normal(n)
    x /= np.linalg.norm(x)
    proposals = []

    def f(x):
        z = a.T @ x
        return np.sum(np.abs(x)) - np.dot(z, z)

    start = time.perf_counter()
    _, fx = geoes(f, Sphere, x, 1 / np.sqrt(n - 1), radius, evaluations, generator(n, run, 1, 37),
                  callback=lambda sigma, x: proposals.append(sigma))
    return fx, time.perf_counter() - start, 1 - (evaluations - 1) / len(proposals)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200, 500])
    p.add_argument("--radius", type=float, nargs="+", default=[1.0])
    p.add_argument("--evaluations", type=int, default=20000)
    p.add_argument("--runs", type=int, default=10)
    args = p.parse_args()
    for n in args.sizes:
        for radius in args.radius:
            value, seconds, truncated = np.transpose([solve(n, r, radius, args.evaluations) for r in range(args.runs)])
            print(f"n = {n}, R = {radius:g}: median f = {np.median(value):.2f}, mean f = {np.mean(value):.2f}, "
                  f"median time = {np.median(seconds):.2f} s, truncated = {np.mean(truncated):.2%}", flush=True)


if __name__ == "__main__":
    main()
