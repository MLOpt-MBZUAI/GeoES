"""GeoES: a (1+1)-evolution strategy on Riemannian manifolds."""
import numpy as np


class Sphere:
    """Unit sphere in R^n with the normalization retraction."""

    @staticmethod
    def dim(x):
        return x.size - 1

    @staticmethod
    def project(x, z):
        return z - x * np.dot(x, z)

    @staticmethod
    def retract(x, xi):
        y = x + xi
        return y / np.linalg.norm(y)


class Grassmann:
    """Subspaces represented by orthonormal N x p matrices, with the polar retraction."""

    @staticmethod
    def dim(x):
        return x.shape[1] * (x.shape[0] - x.shape[1])

    @staticmethod
    def project(x, z):
        return z - x @ (x.T @ z)

    @staticmethod
    def retract(x, xi):
        y = x + xi
        w, v = np.linalg.eigh(y.T @ y)
        return y @ ((v / np.sqrt(w)) @ v.T)


def geoes(f, manifold, x, sigma0, radius, evaluations, rng, step="gaussian", callback=None):
    """Minimize f from x with at most `evaluations` objective values, including f(x).

    Iteration k draws a standard Gaussian U in the tangent space at x and uses sigma_k = sigma0 / sqrt(k + 1).

    step="gaussian":  the tangent step is sigma_k U. A step longer than `radius` is skipped without an evaluation.
    step="spherical": the tangent step has the direction of U and length min(radius, sigma_k sqrt(d)).

    The trial replaces x if its value is not larger. `callback(sigma_k, x)` is called at the start of each iteration.
    """
    fx, count, k = f(x), 1, 0
    while count < evaluations:
        sigma = sigma0 / np.sqrt(k + 1)
        if callback:
            callback(sigma, x)
        u = manifold.project(x, rng.standard_normal(x.shape))
        length = np.linalg.norm(u)
        if step == "spherical":
            sigma = min(radius, sigma * np.sqrt(manifold.dim(x))) / length
        k += 1
        if step == "gaussian" and sigma * length > radius:
            continue
        y = manifold.retract(x, sigma * u)
        fy = f(y)
        count += 1
        if fy <= fx:
            x, fx = y, fy
    return x, fx
