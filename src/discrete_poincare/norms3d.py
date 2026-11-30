"""
L^2 operator norms of discrete Poincare and Bogovskii operators.

For P : V_h^k -> V_h^{k-1} the function ``operator_norm`` computes

    ||P||       = sup_{u in V_h^k}      ||P u||_{L^2} / ||u||_{L^2}       (exact=False)
    ||P||_exact = sup_{u in d V_h^{k-1}} ||P u||_{L^2} / ||u||_{L^2}       (exact=True).

With ``boundary=True`` the spaces are those with vanishing traces (mean zero
for k = 3), as for the Bogovskii operators.  The exact forms are reached
through the L^2-orthogonal projection Pi = d H^k onto d V_h^{k-1}, where H^k
is the operator of (8.1) in ``baselines3d``; (8.1a) shows that d H^k is that
projection.

The square of the norm is the largest eigenvalue of the generalized problem

    Pi^T P^T M_{k-1} P Pi x = lambda M_k x,

which is computed with Lanczos (``scipy.sparse.linalg.eigsh``) using a
factorization of the mass matrix M_k.  Here Pi^T = M_k Pi M_k^{-1}, since Pi
is M_k-self-adjoint.  For P = H^k, ||H^k||_exact is the discrete Poincare
constant of the Whitney complex, the smallest possible value for any potential.
"""

import numpy as np
import scipy.sparse.linalg as spla

from .baselines3d import BStarOperator, DirectSolver
from .whitney3d import mass_matrix


class _Restricted:
    """Full-length cochains <-> coefficient vectors of V_h^k (or of the spaces with zero traces)."""

    def __init__(self, mesh, k, boundary):
        self.mesh, self.k, self.boundary = mesh, k, boundary
        self.n_full = mesh.num_simplices(k)
        self.idx = mesh.interior(k) if boundary else np.arange(self.n_full)
        self.mean_zero = boundary and k == 3

    def extend(self, x):
        out = np.zeros(self.n_full)
        out[self.idx] = x
        return out

    def restrict(self, y):
        return np.asarray(y)[self.idx]

    def project(self, x):
        """Orthogonal projection onto mean-zero 3-forms when needed (identity otherwise)."""
        if not self.mean_zero:
            return x
        vol = self.mesh.volumes
        return x - vol * (x.sum() / vol.sum())


def operator_norm(mesh, k, apply, apply_T, exact=True, boundary=False, bstar=None, tol=1e-6,
                  ncv=24, maxiter=None, backend="auto", return_vector=False, seed=0):
    """L^2 operator norm of a linear map P^k given by ``apply`` / ``apply_T``.

    ``apply`` maps full-length k-cochains to full-length (k-1)-cochains and ``apply_T`` is
    its transpose.  ``bstar`` may pass a prebuilt BStarOperator(mesh, k, boundary) (used for
    the projection onto exact forms).  The Lanczos method starts from a random vector drawn
    with ``seed``, so that the result is reproducible.  Returns the norm (and a maximizing u
    if requested).
    """
    Rin = _Restricted(mesh, k, boundary)
    Rout = _Restricted(mesh, k - 1, boundary)
    M_in = mass_matrix(mesh, k, boundary=boundary)
    M_out = mass_matrix(mesh, k - 1, boundary=boundary)
    Minv = DirectSolver(M_in, backend, kind="spd")
    if exact:
        H = bstar if bstar is not None else BStarOperator(mesh, k, boundary=boundary,
                                                          backend=backend)
        d = mesh.d(k - 1, boundary=boundary)  # maps restricted (k-1) to restricted k cochains

        def Pi(x):  # M-orthogonal projection onto exact forms (restricted coefficients)
            return d @ Rout.restrict(H(Rin.extend(x)))

    elif Rin.mean_zero:
        Pi = Rin.project
    else:
        def Pi(x):
            return x

    def PiT(y):  # the transpose of Pi (M-orthogonal projections: Pi^T = M Pi M^{-1})
        if not exact and not Rin.mean_zero:
            return y
        return M_in @ Pi(Minv.solve(y))

    def A(x):  # Pi^T P^T M_out P Pi, symmetric
        x = np.ravel(x)
        v = Rout.restrict(apply(Rin.extend(Pi(x))))
        y = Rin.restrict(apply_T(Rout.extend(M_out @ v)))
        return PiT(y)

    n = len(Rin.idx)
    Aop = spla.LinearOperator((n, n), matvec=A, dtype=float)
    Mop = spla.aslinearoperator(M_in)
    Minvop = spla.LinearOperator((n, n), matvec=Minv.solve, dtype=float)
    v0 = np.random.default_rng(seed).standard_normal(n)
    vals, vecs = spla.eigsh(Aop, k=1, M=Mop, Minv=Minvop, which="LA", tol=tol,
                            ncv=min(ncv, n - 1), maxiter=maxiter, v0=v0)
    norm = float(np.sqrt(max(vals[0], 0.0)))
    if return_vector:
        return norm, Rin.extend(Pi(vecs[:, 0]))
    return norm


def matrix_operator(A):
    """(apply, apply_T) for an explicit sparse matrix."""
    return (lambda u: A @ u), (lambda z: A.T @ z)
