"""
Lowest-order Whitney forms on tetrahedral meshes (P1, Nedelec 1st kind, RT0, DG0).

Vector proxies are used throughout:
  k = 0 : scalar function               (basis lambda_i)
  k = 1 : vector field, circulation      (basis lambda_a grad lambda_b - lambda_b grad lambda_a)
  k = 2 : vector field, flux             (basis 2 sum_cyc lambda_a grad lambda_b x grad lambda_c)
  k = 3 : density                        (basis 1/|T| on positively oriented T)
The degrees of freedom are the integrals over the oriented simplices of
``mesh3d`` (de Rham map), so Whitney interpolation commutes with d and
``d`` acts on coefficient vectors through ``mesh.incidence()``.
"""

import numpy as np
import scipy.sparse as sp
from scipy.special import roots_jacobi, roots_legendre

from .mesh3d import LOCAL_EDGES, LOCAL_FACES

# ======================================================================
# Quadrature (collapsed Gauss-Jacobi rules, positive weights, any degree)
# ======================================================================


def _gauss_jacobi01(n, alpha):
    """n-point rule on [0, 1] for weight (1 - s)^alpha; weights sum to 1/(alpha+1)."""
    t, w = roots_jacobi(n, alpha, 0.0)
    return (1.0 + t) / 2.0, w / 2.0 ** (alpha + 1)


def line_quadrature(degree):
    """Points s in [0,1] and weights (summing to 1) exact for polynomials of the given degree."""
    n = degree // 2 + 1
    t, w = roots_legendre(n)
    return (1.0 + t) / 2.0, w / 2.0


def triangle_quadrature(degree):
    """Barycentric points (nq, 3) and weights summing to 1 (fraction of the area)."""
    n = degree // 2 + 1
    s1, w1 = _gauss_jacobi01(n, 1.0)
    s2, w2 = line_quadrature(degree)
    S1, S2 = np.meshgrid(s1, s2, indexing="ij")
    W = np.outer(w1, w2)
    x, y = S1.ravel(), (S2 * (1 - S1)).ravel()
    bary = np.stack([1 - x - y, x, y], axis=1)
    return bary, 2.0 * W.ravel()


def tet_quadrature(degree):
    """Barycentric points (nq, 4) and weights summing to 1 (fraction of the volume)."""
    n = degree // 2 + 1
    s1, w1 = _gauss_jacobi01(n, 2.0)
    s2, w2 = _gauss_jacobi01(n, 1.0)
    s3, w3 = line_quadrature(degree)
    S1, S2, S3 = np.meshgrid(s1, s2, s3, indexing="ij")
    W = w1[:, None, None] * w2[None, :, None] * w3[None, None, :]
    x = S1.ravel()
    y = (S2 * (1 - S1)).ravel()
    z = (S3 * (1 - S1) * (1 - S2)).ravel()
    bary = np.stack([1 - x - y - z, x, y, z], axis=1)
    return bary, 6.0 * W.ravel()


# ======================================================================
# Basis functions
# ======================================================================


def barycentric_gradients(mesh):
    """(nt, 4, 3) gradients of the barycentric coordinates of each tetrahedron."""
    p = mesh.vertices[mesh.tets]
    jac = p[:, 1:, :] - p[:, :1, :]
    g = np.empty((mesh.num_tets, 4, 3))
    g[:, 1:, :] = np.linalg.inv(jac).transpose(0, 2, 1)
    g[:, 0, :] = -g[:, 1:, :].sum(axis=1)
    return g


def _face_terms():
    """For local face f = (a,b,c): vertices (a, b, c) and pairs ((b,c), (c,a), (a,b))."""
    verts = LOCAL_FACES.copy()
    pairs = np.stack([verts[:, [1, 2]], verts[:, [2, 0]], verts[:, [0, 1]]], axis=1)
    return verts, pairs  # (4, 3), (4, 3, 2)


def whitney_basis(mesh, k, bary, grads=None, tets=None):
    """Values of the local Whitney k-form basis at barycentric points.

    Parameters
    ----------
    bary : (nq, 4) barycentric coordinates (same points in every tetrahedron)
    tets : optional subset of tetrahedra
    Returns an array of shape (nt, nq, n_local, ncomp), ncomp = 3 for k = 1, 2 and 1 otherwise.
    """
    if tets is None:
        tets = np.arange(mesh.num_tets)
    nt, nq = len(tets), len(bary)
    if k == 0:
        return np.broadcast_to(bary[None, :, :, None], (nt, nq, 4, 1))
    if k == 3:
        val = 1.0 / mesh.volumes[tets]
        return np.broadcast_to(val[:, None, None, None], (nt, nq, 1, 1))
    g = barycentric_gradients(mesh)[tets] if grads is None else grads[tets]
    if k == 1:
        a, b = LOCAL_EDGES[:, 0], LOCAL_EDGES[:, 1]
        return (bary[None, :, a, None] * g[:, None, b, :]
                - bary[None, :, b, None] * g[:, None, a, :])
    if k == 2:
        verts, pairs = _face_terms()
        X = np.cross(g[:, pairs[..., 0], :], g[:, pairs[..., 1], :])  # (nt, 4, 3, 3)
        return 2.0 * np.einsum("qfi,tfic->tqfc", bary[:, verts], X)
    raise ValueError("k must be 0, 1, 2 or 3")


def whitney_d_basis(mesh, k, grads=None):
    """Constant values of d of the local Whitney k-form basis, shape (nt, n_local, ncomp)."""
    g = barycentric_gradients(mesh) if grads is None else grads
    if k == 0:
        return g  # grad lambda_i
    if k == 1:
        a, b = LOCAL_EDGES[:, 0], LOCAL_EDGES[:, 1]
        return 2.0 * np.cross(g[:, a, :], g[:, b, :])
    if k == 2:
        verts = LOCAL_FACES
        det = np.einsum("tfc,tfc->tf", g[:, verts[:, 0], :],
                        np.cross(g[:, verts[:, 1], :], g[:, verts[:, 2], :]))
        return (6.0 * det)[:, :, None]
    raise ValueError("k must be 0, 1 or 2")


# ======================================================================
# Mass matrices
# ======================================================================


def _assemble(mesh, k, local):
    idx = mesh.local_to_global(k)
    nl = idx.shape[1]
    rows = np.repeat(idx, nl, axis=1).ravel()
    cols = np.tile(idx, (1, nl)).ravel()
    n = mesh.num_simplices(k)
    return sp.csr_matrix((local.ravel(), (rows, cols)), shape=(n, n))


def local_mass_matrices(mesh, k, grads=None):
    """Exact local L^2 mass matrices of the Whitney k-forms, shape (nt, nl, nl)."""
    vol = mesh.volumes
    m = (np.ones((4, 4)) + np.eye(4)) / 20.0  # int lambda_i lambda_j / |T|
    if k == 0:
        return vol[:, None, None] * m[None]
    if k == 3:
        return (1.0 / vol)[:, None, None]
    g = barycentric_gradients(mesh) if grads is None else grads
    if k == 1:
        G = np.einsum("tic,tjc->tij", g, g)
        a, b = LOCAL_EDGES[:, 0], LOCAL_EDGES[:, 1]
        A, B = a[:, None], b[:, None]
        C, D = a[None, :], b[None, :]
        loc = (G[:, B, D] * m[A, C] - G[:, B, C] * m[A, D]
               - G[:, A, D] * m[B, C] + G[:, A, C] * m[B, D])
        return vol[:, None, None] * loc
    if k == 2:
        verts, pairs = _face_terms()
        X = np.cross(g[:, pairs[..., 0], :], g[:, pairs[..., 1], :])  # (nt, 4, 3, 3)
        dots = np.einsum("tfic,tgjc->tfigj", X, X)
        mm = m[verts[:, :, None, None], verts[None, None, :, :]]  # (4, 3, 4, 3)
        return 4.0 * vol[:, None, None] * np.einsum("figj,tfigj->tfg", mm, dots)
    raise ValueError("k must be 0, 1, 2 or 3")


def mass_matrix(mesh, k, boundary=False, chunk=200_000):
    """Global L^2 mass matrix M_k of the Whitney k-forms (CSR).

    With ``boundary=True`` the matrix is restricted to the interior simplices,
    i.e. to the spaces with vanishing tangential trace (for k = 3 nothing changes).
    """
    if k == 3:
        M = sp.diags(1.0 / mesh.volumes).tocsr()
    else:
        grads = barycentric_gradients(mesh) if k in (1, 2) else None
        nt = mesh.num_tets
        M = None
        for s in range(0, nt, chunk):
            sl = slice(s, min(nt, s + chunk))
            loc = local_mass_matrices(_SubMesh(mesh, sl), k,
                                      grads=None if grads is None else grads[sl])
            part = _assemble(_SubMesh(mesh, sl), k, loc)
            M = part if M is None else M + part
    if boundary and k < 3:
        i = mesh.interior(k)
        M = M[i][:, i].tocsr()
    return M


class _SubMesh:
    """Lightweight view of a contiguous range of tetrahedra (for chunked assembly)."""

    def __init__(self, mesh, sl):
        self._m, self._sl = mesh, sl
        self.volumes = mesh.volumes[sl]
        self.num_tets = len(self.volumes)

    def local_to_global(self, k):
        if k == 3:
            return np.arange(self._m.num_tets)[self._sl][:, None]
        return self._m.local_to_global(k)[self._sl]

    def num_simplices(self, k):
        return self._m.num_simplices(k)


# ======================================================================
# de Rham maps (degrees of freedom of smooth forms)
# ======================================================================


def de_rham(mesh, k, field, degree=6, simplices=None):
    """Integrals of a smooth k-form over the oriented k-simplices.

    ``field`` maps points (n, 3) to values: scalars (n,) for k = 0, 3 and
    vectors (n, 3) for k = 1 (circulation) and k = 2 (flux).
    """
    X = mesh.vertices
    if k == 0:
        idx = np.arange(mesh.num_vertices) if simplices is None else simplices
        return np.asarray(field(X[idx]), dtype=float)
    S = mesh.simplices(k)
    if simplices is not None:
        S = S[simplices]
    if k == 1:
        s, w = line_quadrature(degree)
        a, b = X[S[:, 0]], X[S[:, 1]]
        t = b - a
        pts = a[:, None, :] + s[None, :, None] * t[:, None, :]
        F = field(pts.reshape(-1, 3)).reshape(len(S), len(s), 3)
        return np.einsum("q,eqc,ec->e", w, F, t)
    if k == 2:
        bary, w = triangle_quadrature(degree)
        P = X[S]  # (nf, 3, 3)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        pts = np.einsum("qi,fic->fqc", bary, P)
        F = field(pts.reshape(-1, 3)).reshape(len(S), len(w), 3)
        return 0.5 * np.einsum("q,fqc,fc->f", w, F, n)
    if k == 3:
        bary, w = tet_quadrature(degree)
        P = X[S]
        pts = np.einsum("qi,tic->tqc", bary, P)
        F = np.asarray(field(pts.reshape(-1, 3)), dtype=float).reshape(len(S), len(w))
        vol = mesh.volumes if simplices is None else mesh.volumes[simplices]
        return vol * (F @ w)
    raise ValueError("k must be 0, 1, 2 or 3")


# ======================================================================
# Evaluation and norms
# ======================================================================


def evaluate(mesh, k, coeffs, tets, bary):
    """Values of the Whitney k-form with coefficients ``coeffs`` at given points.

    ``tets`` (n,) are the containing tetrahedra and ``bary`` (n, 4) the barycentric
    coordinates of the points in them. Returns (n,) or (n, 3).
    """
    tets = np.asarray(tets)
    g = barycentric_gradients(mesh)[tets] if k in (1, 2) else None
    idx = mesh.local_to_global(k)[tets]
    c = coeffs[idx]  # (n, nl)
    if k == 0:
        return np.einsum("ni,ni->n", c, bary)
    if k == 3:
        return c[:, 0] / mesh.volumes[tets]
    if k == 1:
        a, b = LOCAL_EDGES[:, 0], LOCAL_EDGES[:, 1]
        phi = bary[:, a, None] * g[:, b, :] - bary[:, b, None] * g[:, a, :]
    else:
        verts, pairs = _face_terms()
        X = np.cross(g[:, pairs[..., 0], :], g[:, pairs[..., 1], :])
        phi = 2.0 * np.einsum("nfi,nfic->nfc", bary[:, verts], X)
    return np.einsum("ni,nic->nc", c, phi)


def l2_error(mesh, k, coeffs, field, degree=4, chunk=20_000):
    """L^2 norm of (Whitney form with coefficients coeffs) - (smooth field)."""
    bary, w = tet_quadrature(degree)
    nq, nt = len(w), mesh.num_tets
    total = 0.0
    for s in range(0, nt, chunk):
        t = np.arange(s, min(nt, s + chunk))
        tets = np.repeat(t, nq)
        vals = evaluate(mesh, k, coeffs, tets, np.tile(bary, (len(t), 1)))
        pts = np.einsum("qi,tic->tqc", bary, mesh.vertices[mesh.tets[t]]).reshape(-1, 3)
        diff = (vals - np.asarray(field(pts), dtype=float)).reshape(len(t), nq, -1)
        total += np.einsum("t,q,tqc->", mesh.volumes[t], w, diff ** 2)
    return float(np.sqrt(total))
