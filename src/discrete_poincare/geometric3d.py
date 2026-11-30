"""
Straight-cone Poincare operators on Whitney forms in 3D (and, at the end of this module, the
operators of a Lipschitz contraction, ``SweepPoincare3D``, and the Bogovskii operators).

For a point a and a Whitney k-form u (k = 1, 2, 3) the cochain

    (P^k u)(sigma) = integral of u over the cone [a, sigma_0, ..., sigma_{k-1}],

for (k-1)-simplices sigma, defines a Whitney (k-1)-form.  If the mesh is
star-shaped with respect to a, Stokes' theorem on each cone gives

    d P^k + P^{k+1} d = id - pi^k,   pi^0 u = u(a),  pi^k = 0 for k >= 1.

This is the operator of Definition 3.6 with the singular cone operator of
Definition 4.7: the operator P_W, with straight cones, of Section 8 of the paper.

The integrals are exact up to rounding.  Each cone S is intersected with the
tetrahedra T it meets.  These are found by walking through face neighbours,
starting from the tetrahedra that contain a.

* k = 1: the segment S is clipped parametrically.
* k = 2: the triangle S is clipped by the four half-spaces of T
  (Sutherland-Hodgman).
* k = 3: S is clipped by the four half-spaces of T, and each clipped piece is
  re-split into at most three tetrahedra.

All three are continuous functions of the data, so (nearly) coplanar faces
need no special treatment.  On every piece the Whitney basis is affine
(k = 1, 2) or constant (k = 3), so midpoint/centroid rules are exact.  The
cost is O(N^{4/3}) on quasi-uniform meshes of N tetrahedra.

The point a should be in general position, i.e. not in a plane spanned by a
mesh face.  ``generic_point`` perturbs a chosen point by 0.1 h.  Each run
records the *coverage* of every cone: the measure of the pieces found divided
by the measure of the cone.  It is 1 when the cone lies in the mesh, so values
below 1 mean the mesh is not star-shaped with respect to a.
"""

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from numba import njit

from .mesh3d import LOCAL_EDGES, LOCAL_FACES
from .whitney3d import barycentric_gradients

_MAXP = 24        # maximal number of polygon vertices after clipping
_MAXT = 96        # maximal number of tetrahedra after clipping a tet by 4 planes (3^4 = 81)

_LE = LOCAL_EDGES.copy()
# for local face (a, b, c): vertices (a, b, c) and pairs ((b, c), (c, a), (a, b))
_FV = LOCAL_FACES.copy()
_FP = np.stack([_FV[:, [1, 2]], _FV[:, [2, 0]], _FV[:, [0, 1]]], axis=1).copy()


# ======================================================================
# numba kernels
# ======================================================================

@njit(cache=True, inline="always")
def _lam(G, E, t, i, x):
    return G[t, i, 0] * x[0] + G[t, i, 1] * x[1] + G[t, i, 2] * x[2] + E[t, i]


@njit(cache=True)
def _separated(GA, EA, PB, nb):
    """True if all points PB[:nb] lie in {lambda_i <= 0} for some plane i of (GA, EA)."""
    for i in range(4):
        sep = True
        for j in range(nb):
            if GA[i, 0] * PB[j, 0] + GA[i, 1] * PB[j, 1] + GA[i, 2] * PB[j, 2] + EA[i] > 0.0:
                sep = False
                break
        if sep:
            return True
    return False


@njit(cache=True)
def _clip_plane(src, n, g, e, dst):
    """Sutherland-Hodgman: keep the part of polygon src[:n] with g.x + e >= 0."""
    m = 0
    if n == 0:
        return 0
    s_prev = g[0] * src[n - 1, 0] + g[1] * src[n - 1, 1] + g[2] * src[n - 1, 2] + e
    for j in range(n):
        jp = n - 1 if j == 0 else j - 1
        s = g[0] * src[j, 0] + g[1] * src[j, 1] + g[2] * src[j, 2] + e
        in_prev, in_cur = s_prev >= 0.0, s >= 0.0
        if in_cur != in_prev:
            t = s_prev / (s_prev - s)
            for c in range(3):
                dst[m, c] = src[jp, c] + t * (src[j, c] - src[jp, c])
            m += 1
        if in_cur:
            for c in range(3):
                dst[m, c] = src[j, c]
            m += 1
        s_prev = s
    return m


@njit(cache=True)
def _clip_polygon_tet(P, n, Gt, Et, buf_a, buf_b):
    """Clip polygon P[:n] by the 4 half-spaces lambda_i >= 0 of a tetrahedron."""
    for i in range(n):
        for c in range(3):
            buf_a[i, c] = P[i, c]
    src, dst = buf_a, buf_b
    m = n
    for i in range(4):
        m = _clip_plane(src, m, Gt[i], Et[i], dst)
        src, dst = dst, src
        if m < 3:
            return src, 0
    return src, m


@njit(cache=True)
def _tet_planes(P, Gs, Es):
    """Barycentric planes of the tetrahedron with vertices P[0..3]; returns det."""
    J = np.empty((3, 3))
    for r in range(3):
        for c in range(3):
            J[r, c] = P[r + 1, c] - P[0, c]
    det = (J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
           - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
           + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]))
    if det == 0.0:
        return 0.0
    inv = np.linalg.inv(J)
    for i in range(3):
        for c in range(3):
            Gs[i + 1, c] = inv[c, i]
    for c in range(3):
        Gs[0, c] = -(Gs[1, c] + Gs[2, c] + Gs[3, c])
    for i in range(4):
        Es[i] = (1.0 if i == 0 else 0.0) - (Gs[i, 0] * P[0, 0] + Gs[i, 1] * P[0, 1] + Gs[i, 2] * P[0, 2])
    return det


@njit(cache=True, inline="always")
def _put(dst, m, v, x):
    for c in range(3):
        dst[m, v, c] = x[c]


@njit(cache=True)
def _clip_tets_by_plane(src, n, g, e, dst):
    """Clip each tetrahedron src[q] by {g.x + e >= 0}; kept parts are written as tets to dst."""
    m = 0
    s = np.empty(4)
    ins = np.empty(4, dtype=np.int64)
    outs = np.empty(4, dtype=np.int64)
    q1 = np.empty(3)
    q2 = np.empty(3)
    q3 = np.empty(3)
    q4 = np.empty(3)
    for q in range(n):
        nin, nout = 0, 0
        for v in range(4):
            s[v] = g[0] * src[q, v, 0] + g[1] * src[q, v, 1] + g[2] * src[q, v, 2] + e
            if s[v] >= 0.0:
                ins[nin] = v
                nin += 1
            else:
                outs[nout] = v
                nout += 1
        if nin == 0:
            continue
        if nin == 4:
            for v in range(4):
                _put(dst, m, v, src[q, v])
            m += 1
            continue
        if nin == 1:
            i = ins[0]
            _put(dst, m, 0, src[q, i])
            for r in range(3):
                j = outs[r]
                t = s[i] / (s[i] - s[j])
                for c in range(3):
                    q1[c] = src[q, i, c] + t * (src[q, j, c] - src[q, i, c])
                _put(dst, m, r + 1, q1)
            m += 1
        elif nin == 3:
            l = outs[0]
            i, j, k = ins[0], ins[1], ins[2]
            ti = s[i] / (s[i] - s[l])
            tj = s[j] / (s[j] - s[l])
            tk = s[k] / (s[k] - s[l])
            for c in range(3):
                q1[c] = src[q, i, c] + ti * (src[q, l, c] - src[q, i, c])
                q2[c] = src[q, j, c] + tj * (src[q, l, c] - src[q, j, c])
                q3[c] = src[q, k, c] + tk * (src[q, l, c] - src[q, k, c])
            # prism A = (p_i, p_j, p_k), B = (q1, q2, q3)
            _put(dst, m, 0, src[q, i]); _put(dst, m, 1, src[q, j]); _put(dst, m, 2, src[q, k]); _put(dst, m, 3, q1)
            _put(dst, m + 1, 0, src[q, j]); _put(dst, m + 1, 1, src[q, k]); _put(dst, m + 1, 2, q1); _put(dst, m + 1, 3, q2)
            _put(dst, m + 2, 0, src[q, k]); _put(dst, m + 2, 1, q1); _put(dst, m + 2, 2, q2); _put(dst, m + 2, 3, q3)
            m += 3
        else:
            i, j = ins[0], ins[1]
            k, l = outs[0], outs[1]
            tik = s[i] / (s[i] - s[k])
            til = s[i] / (s[i] - s[l])
            tjk = s[j] / (s[j] - s[k])
            tjl = s[j] / (s[j] - s[l])
            for c in range(3):
                q1[c] = src[q, i, c] + tik * (src[q, k, c] - src[q, i, c])
                q2[c] = src[q, i, c] + til * (src[q, l, c] - src[q, i, c])
                q3[c] = src[q, j, c] + tjk * (src[q, k, c] - src[q, j, c])
                q4[c] = src[q, j, c] + tjl * (src[q, l, c] - src[q, j, c])
            # prism A = (p_i, q_ik, q_il), B = (p_j, q_jk, q_jl)
            _put(dst, m, 0, src[q, i]); _put(dst, m, 1, q1); _put(dst, m, 2, q2); _put(dst, m, 3, src[q, j])
            _put(dst, m + 1, 0, q1); _put(dst, m + 1, 1, q2); _put(dst, m + 1, 2, src[q, j]); _put(dst, m + 1, 3, q3)
            _put(dst, m + 2, 0, q2); _put(dst, m + 2, 1, src[q, j]); _put(dst, m + 2, 2, q3); _put(dst, m + 2, 3, q4)
            m += 3
    return m


@njit(cache=True)
def _tets_volume(T, n):
    vol = 0.0
    for q in range(n):
        ax, ay, az = T[q, 1, 0] - T[q, 0, 0], T[q, 1, 1] - T[q, 0, 1], T[q, 1, 2] - T[q, 0, 2]
        bx, by, bz = T[q, 2, 0] - T[q, 0, 0], T[q, 2, 1] - T[q, 0, 1], T[q, 2, 2] - T[q, 0, 2]
        cx, cy, cz = T[q, 3, 0] - T[q, 0, 0], T[q, 3, 1] - T[q, 0, 1], T[q, 3, 2] - T[q, 0, 2]
        det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
        vol += abs(det) / 6.0
    return vol


@njit(cache=True, nogil=True)
def _cone_kernel(k, lo, hi, targets, a, X, G, E, vols, nbr, seeds, coef, want_matrix):
    """Cone integrals for targets[lo:hi] (each (k, 3) vertex coordinates).

    coef : (nt, nloc) local coefficients of u (apply mode), ignored for matrices.
    Returns (values, coverage, rows, tets, local_vals).
    """
    nt = X.shape[0]
    nloc = 6 if k == 1 else (4 if k == 2 else 1)
    n = hi - lo
    values = np.zeros(n)
    coverage = np.zeros(n)
    cap = max(16, 64 * n) if want_matrix else 1
    rows = np.empty(cap, dtype=np.int64)
    tets = np.empty(cap, dtype=np.int64)
    lvals = np.empty((cap, nloc))
    count = 0
    visited = -np.ones(nt, dtype=np.int64)
    queue = np.empty(nt, dtype=np.int64)
    P = np.empty((_MAXP, 3))
    buf_a = np.empty((_MAXP, 3))
    buf_b = np.empty((_MAXP, 3))
    tb_a = np.empty((_MAXT, 4, 3))
    tb_b = np.empty((_MAXT, 4, 3))
    S = np.empty((4, 3))
    S0 = np.empty((4, 3))  # S shifted by -a (k = 3)
    GS = np.empty((4, 3))
    ES = np.empty(4)
    loc = np.empty(nloc)
    Tp = np.empty((4, 3))
    lam = np.empty(4)
    NS = np.zeros(3)
    mid = np.empty(3)
    d = np.empty(3)
    ctr = np.empty(3)
    gsh = np.empty(3)

    for s in range(lo, hi):
        # the cone S = [a, sigma]
        for c in range(3):
            S[0, c] = a[c]
        for v in range(k):
            for c in range(3):
                S[v + 1, c] = targets[s, v, c]
        measure = 0.0
        orient = 1.0
        if k == 1:
            measure = 1.0
        elif k == 2:
            ux, uy, uz = S[1, 0] - S[0, 0], S[1, 1] - S[0, 1], S[1, 2] - S[0, 2]
            vx, vy, vz = S[2, 0] - S[0, 0], S[2, 1] - S[0, 1], S[2, 2] - S[0, 2]
            NS[0] = 0.5 * (uy * vz - uz * vy)
            NS[1] = 0.5 * (uz * vx - ux * vz)
            NS[2] = 0.5 * (ux * vy - uy * vx)
            measure = np.sqrt(NS[0] ** 2 + NS[1] ** 2 + NS[2] ** 2)
        else:
            det = _tet_planes(S, GS, ES)
            measure = abs(det) / 6.0
            orient = 1.0 if det > 0 else -1.0
            for v in range(4):
                for c in range(3):
                    S0[v, c] = S[v, c] - a[c]
        if measure <= 1e-300:
            coverage[s - lo] = 1.0  # degenerate cone: the integral is zero
            continue
        # breadth-first walk through face neighbours
        head, tail = 0, 0
        for q in range(seeds.shape[0]):
            visited[seeds[q]] = s
            queue[tail] = seeds[q]
            tail += 1
        val, cov = 0.0, 0.0
        while head < tail:
            t = queue[head]
            head += 1
            for i in range(nloc):
                loc[i] = 0.0
            piece = 0.0
            nonempty = False
            if k == 1:
                t0, t1 = 0.0, 1.0
                for i in range(4):
                    lp = _lam(G, E, t, i, S[0])
                    lq = _lam(G, E, t, i, S[1])
                    if lp < 0.0 and lq < 0.0:
                        t0, t1 = 1.0, 0.0
                        break
                    if lp < 0.0:
                        tc = lp / (lp - lq)
                        if tc > t0:
                            t0 = tc
                    elif lq < 0.0:
                        tc = lp / (lp - lq)
                        if tc < t1:
                            t1 = tc
                if t1 > t0:
                    nonempty = True
                    piece = t1 - t0
                    for c in range(3):
                        d[c] = S[1, c] - S[0, c]
                        mid[c] = S[0, c] + 0.5 * (t0 + t1) * d[c]
                    for i in range(4):
                        lam[i] = _lam(G, E, t, i, mid)
                    for j in range(6):
                        ea, eb = _LE[j, 0], _LE[j, 1]
                        acc = 0.0
                        for c in range(3):
                            acc += d[c] * (lam[ea] * G[t, eb, c] - lam[eb] * G[t, ea, c])
                        loc[j] = piece * acc
            elif k == 2:
                for v in range(3):
                    for c in range(3):
                        P[v, c] = S[v, c]
                m = 0
                Q = buf_a
                if not _separated(G[t], E[t], P, 3):
                    # t must straddle the plane of S
                    npos, nneg = 0, 0
                    for v in range(4):
                        sd = ((X[t, v, 0] - a[0]) * NS[0] + (X[t, v, 1] - a[1]) * NS[1]
                              + (X[t, v, 2] - a[2]) * NS[2])
                        if sd > 0.0:
                            npos += 1
                        elif sd < 0.0:
                            nneg += 1
                    if npos > 0 and nneg > 0:
                        Q, m = _clip_polygon_tet(P, 3, G[t], E[t], buf_a, buf_b)
                if m >= 3:
                    area = 0.0
                    for j in range(1, m - 1):
                        ux, uy, uz = Q[j, 0] - Q[0, 0], Q[j, 1] - Q[0, 1], Q[j, 2] - Q[0, 2]
                        vx, vy, vz = Q[j + 1, 0] - Q[0, 0], Q[j + 1, 1] - Q[0, 1], Q[j + 1, 2] - Q[0, 2]
                        nx = 0.5 * (uy * vz - uz * vy)
                        ny = 0.5 * (uz * vx - ux * vz)
                        nz = 0.5 * (ux * vy - uy * vx)
                        area += (nx * NS[0] + ny * NS[1] + nz * NS[2]) / measure
                        for c in range(3):
                            ctr[c] = (Q[0, c] + Q[j, c] + Q[j + 1, c]) / 3.0
                        for i in range(4):
                            lam[i] = _lam(G, E, t, i, ctr)
                        for f in range(4):
                            fx, fy, fz = 0.0, 0.0, 0.0
                            for r in range(3):
                                p0, p1 = _FP[f, r, 0], _FP[f, r, 1]
                                cx = G[t, p0, 1] * G[t, p1, 2] - G[t, p0, 2] * G[t, p1, 1]
                                cy = G[t, p0, 2] * G[t, p1, 0] - G[t, p0, 0] * G[t, p1, 2]
                                cz = G[t, p0, 0] * G[t, p1, 1] - G[t, p0, 1] * G[t, p1, 0]
                                lv = lam[_FV[f, r]]
                                fx += lv * cx
                                fy += lv * cy
                                fz += lv * cz
                            loc[f] += 2.0 * (fx * nx + fy * ny + fz * nz)
                    if area > 0.0:
                        nonempty = True
                        piece = area / measure
            else:
                for v in range(4):
                    for c in range(3):
                        Tp[v, c] = X[t, v, c]
                if not (_separated(G[t], E[t], S, 4) or _separated(GS, ES, Tp, 4)):
                    # clip S (shifted by -a) by the four half-spaces of t
                    for v in range(4):
                        for c in range(3):
                            tb_a[0, v, c] = S0[v, c]
                    src, dst = tb_a, tb_b
                    nq = 1
                    for i in range(4):
                        for c in range(3):
                            gsh[c] = G[t, i, c]
                        esh = _lam(G, E, t, i, a)  # plane offset in shifted coordinates
                        nq = _clip_tets_by_plane(src, nq, gsh, esh, dst)
                        src, dst = dst, src
                        if nq == 0:
                            break
                    if nq > 0:
                        vol = _tets_volume(src, nq)
                        if vol > 0.0:
                            nonempty = True
                            piece = vol / measure
                            loc[0] = orient * vol / vols[t]
            if nonempty:
                cov += piece
                if want_matrix:
                    if count == cap:
                        cap2 = 2 * cap
                        r2 = np.empty(cap2, dtype=np.int64)
                        t2 = np.empty(cap2, dtype=np.int64)
                        l2 = np.empty((cap2, nloc))
                        r2[:cap] = rows
                        t2[:cap] = tets
                        l2[:cap] = lvals
                        rows, tets, lvals, cap = r2, t2, l2, cap2
                    rows[count] = s
                    tets[count] = t
                    for i in range(nloc):
                        lvals[count, i] = loc[i]
                    count += 1
                else:
                    for i in range(nloc):
                        val += loc[i] * coef[t, i]
                for i in range(4):
                    nb = nbr[t, i]
                    if nb >= 0 and visited[nb] != s:
                        visited[nb] = s
                        queue[tail] = nb
                        tail += 1
        values[s - lo] = val
        coverage[s - lo] = cov
    return values, coverage, rows[:count], tets[:count], lvals[:count]


# ======================================================================
# Python interface
# ======================================================================


def generic_point(mesh, x, rel=0.1, seed=0):
    """Perturb x by rel * h in a random direction (general position for the cones)."""
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(3)
    return np.asarray(x, float) + rel * mesh.mesh_size() * d / np.linalg.norm(d)


class ConePoincare3D:
    """Straight-cone Poincare operators P^1, P^2, P^3 for the Whitney complex.

    Parameters
    ----------
    mesh : TetMesh (star-shaped with respect to a)
    a : point in the mesh, in general position (see ``generic_point``)
    threads : number of worker threads (default: all cores)

    ``apply(k, u)`` returns the (k-1)-cochain P^k u; ``matrix(k)`` the sparse
    matrix of P^k.  ``coverage`` holds the last computed cone coverages.
    """

    def __init__(self, mesh, a, threads=None, warn_coverage=True):
        t0 = time.perf_counter()
        self.mesh = mesh
        self.a = np.asarray(a, dtype=float)
        self.threads = threads or os.cpu_count() or 1
        self.warn_coverage = warn_coverage
        self.X = np.ascontiguousarray(mesh.vertices[mesh.tets])
        self.G = np.ascontiguousarray(barycentric_gradients(mesh))
        self.E = 1.0 * (np.arange(4) == 0)[None, :] - np.einsum("tic,tc->ti", self.G, self.X[:, 0])
        # neighbours across the face opposite local vertex i
        ft = mesh.face_tets[mesh.tet_faces]  # (nt, 4, 2)
        me = np.arange(mesh.num_tets)[:, None]
        self.nbr = np.where(ft[..., 0] == me, ft[..., 1], ft[..., 0]).astype(np.int64)
        lam_a = np.einsum("tic,c->ti", self.G, self.a) + self.E
        self.seeds = np.flatnonzero(lam_a.min(axis=1) >= -1e-10).astype(np.int64)
        if len(self.seeds) == 0:
            raise ValueError("the point a is not inside the mesh")
        self.lambda_a = lam_a[self.seeds[0]]
        self.coverage = None
        self.setup_time = time.perf_counter() - t0
        self.last_time = None

    def _targets(self, k):
        m = self.mesh
        S = (None, np.arange(m.num_vertices)[:, None], m.edges, m.faces)[k]
        return np.ascontiguousarray(m.vertices[S])

    def _run(self, k, coef, want_matrix):
        targets = self._targets(k)
        n = len(targets)
        nchunk = max(1, min(n, 8 * self.threads))
        cuts = np.linspace(0, n, nchunk + 1).astype(np.int64)
        args = (targets, self.a, self.X, self.G, self.E, self.mesh.volumes, self.nbr,
                self.seeds, coef, want_matrix)
        jobs = [(int(cuts[i]), int(cuts[i + 1])) for i in range(nchunk) if cuts[i + 1] > cuts[i]]
        if self.threads > 1:
            with ThreadPoolExecutor(self.threads) as ex:
                res = list(ex.map(lambda lh: _cone_kernel(k, lh[0], lh[1], *args), jobs))
        else:
            res = [_cone_kernel(k, lo, hi, *args) for lo, hi in jobs]
        values = np.concatenate([r[0] for r in res])
        self.coverage = np.concatenate([r[1] for r in res])
        if self.warn_coverage:
            bad = np.abs(self.coverage - 1.0) > 1e-8
            if np.any(bad):
                warnings.warn(f"{bad.sum()} cones are not covered by the mesh (min coverage "
                              f"{self.coverage.min():.6f}): the mesh is not star-shaped with "
                              f"respect to a, or a is not in general position")
        return values, res

    def apply(self, k, u):
        """The (k-1)-cochain P^k u for a k-cochain u (k = 1, 2, 3)."""
        if k not in (1, 2, 3):
            raise ValueError("k must be 1, 2 or 3")
        t0 = time.perf_counter()
        coef = np.ascontiguousarray(np.asarray(u, dtype=float)[self.mesh.local_to_global(k)])
        values, _ = self._run(k, coef, False)
        self.last_time = time.perf_counter() - t0
        return values

    def matrix(self, k):
        """Sparse matrix of P^k : C^k -> C^{k-1}."""
        if k not in (1, 2, 3):
            raise ValueError("k must be 1, 2 or 3")
        t0 = time.perf_counter()
        _, res = self._run(k, np.zeros((1, 1)), True)
        rows = np.concatenate([r[2] for r in res])
        tets = np.concatenate([r[3] for r in res])
        lv = np.concatenate([r[4] for r in res])
        nloc = lv.shape[1]
        cols = self.mesh.local_to_global(k)[tets]  # (nnz, nloc)
        P = sp.csr_matrix((lv.ravel(), (np.repeat(rows, nloc), cols.ravel())),
                          shape=(self.mesh.num_simplices(k - 1), self.mesh.num_simplices(k)))
        self.last_time = time.perf_counter() - t0
        return P

    def evaluate_0form_at_a(self, w0):
        """pi^0 w0 = w0(a) for a Whitney 0-form (P1 function)."""
        return float(np.asarray(w0)[self.mesh.tets[self.seeds[0]]] @ self.lambda_a)


# ======================================================================
# Discrete Bogovskii operator (Section 7): integrals over shadows
# ======================================================================
#
# Since Co^S(sigma) = L[a, sigma] and Co^vee(sigma) = L^vee[a, sigma] agree on
# Q_k, definition (7.6) reads
#
#     (B u)(sigma) = - integral of u over shadow(sigma),
#     shadow(sigma) = {a + s (y - a) : y in sigma, s >= 1}, oriented as [a, sigma].
#
# u is the zero extension of a Whitney form with vanishing traces, so the
# shadow can be truncated at s = smax, beyond the mesh.  The truncated shadow
# is a segment (k = 1), a trapezoid (k = 2) or a triangular frustum (k = 3,
# split into three tetrahedra).  The walk starts from the tetrahedra containing sigma.

_MAXT3 = 3 * 81 + 13


@njit(cache=True, nogil=True)
def _shadow_kernel(k, lo, hi, targets, smax, a, X, G, E, vols, nbr, seed_ptr, seed_idx, coef,
                   want_matrix):
    nt = X.shape[0]
    nloc = 6 if k == 1 else (4 if k == 2 else 1)
    n = hi - lo
    values = np.zeros(n)
    cap = max(16, 64 * n) if want_matrix else 1
    rows = np.empty(cap, dtype=np.int64)
    tets = np.empty(cap, dtype=np.int64)
    lvals = np.empty((cap, nloc))
    count = 0
    visited = -np.ones(nt, dtype=np.int64)
    queue = np.empty(nt, dtype=np.int64)
    P = np.empty((_MAXP, 3))
    buf_a = np.empty((_MAXP, 3))
    buf_b = np.empty((_MAXP, 3))
    tb_a = np.empty((_MAXT3, 4, 3))
    tb_b = np.empty((_MAXT3, 4, 3))
    near = np.empty((3, 3))
    far = np.empty((3, 3))
    Sbig = np.empty((4, 3))
    GS = np.empty((4, 3))
    ES = np.empty(4)
    R = np.empty((6, 3))
    prism0 = np.empty((3, 4, 3))
    loc = np.empty(nloc)
    Tp = np.empty((4, 3))
    lam = np.empty(4)
    NS = np.zeros(3)
    mid = np.empty(3)
    d = np.empty(3)
    ctr = np.empty(3)
    gsh = np.empty(3)

    for s in range(lo, hi):
        for v in range(k):
            for c in range(3):
                near[v, c] = targets[s, v, c]
                far[v, c] = a[c] + smax[s] * (targets[s, v, c] - a[c])
        orient = 1.0
        skip = False
        if k == 2:
            ux, uy, uz = near[0, 0] - a[0], near[0, 1] - a[1], near[0, 2] - a[2]
            vx, vy, vz = near[1, 0] - a[0], near[1, 1] - a[1], near[1, 2] - a[2]
            NS[0] = 0.5 * (uy * vz - uz * vy)
            NS[1] = 0.5 * (uz * vx - ux * vz)
            NS[2] = 0.5 * (ux * vy - uy * vx)
            nrm = np.sqrt(NS[0] ** 2 + NS[1] ** 2 + NS[2] ** 2)
            if nrm <= 1e-300:
                skip = True
            # trapezoid (v0, v0', v1', v1): same orientation as [a, v0, v1]
            for c in range(3):
                P[0, c] = near[0, c]
                P[1, c] = far[0, c]
                P[2, c] = far[1, c]
                P[3, c] = near[1, c]
        elif k == 3:
            for c in range(3):
                Sbig[0, c] = a[c]
            for v in range(3):
                for c in range(3):
                    Sbig[v + 1, c] = far[v, c]
            det = _tet_planes(Sbig, GS, ES)
            if det == 0.0:
                skip = True
            orient = 1.0 if det > 0 else -1.0
            for v in range(3):
                for c in range(3):
                    R[v, c] = near[v, c]
                    R[v + 3, c] = far[v, c]
            # prism (near) -> (far): [A0,A1,A2,B0], [A1,A2,B0,B1], [A2,B0,B1,B2], shifted by -a
            for c in range(3):
                prism0[0, 0, c] = near[0, c] - a[c]
                prism0[0, 1, c] = near[1, c] - a[c]
                prism0[0, 2, c] = near[2, c] - a[c]
                prism0[0, 3, c] = far[0, c] - a[c]
                prism0[1, 0, c] = near[1, c] - a[c]
                prism0[1, 1, c] = near[2, c] - a[c]
                prism0[1, 2, c] = far[0, c] - a[c]
                prism0[1, 3, c] = far[1, c] - a[c]
                prism0[2, 0, c] = near[2, c] - a[c]
                prism0[2, 1, c] = far[0, c] - a[c]
                prism0[2, 2, c] = far[1, c] - a[c]
                prism0[2, 3, c] = far[2, c] - a[c]
        if skip:
            continue
        head, tail = 0, 0
        for q in range(seed_ptr[s], seed_ptr[s + 1]):
            t = seed_idx[q]
            visited[t] = s
            queue[tail] = t
            tail += 1
        val = 0.0
        while head < tail:
            t = queue[head]
            head += 1
            for i in range(nloc):
                loc[i] = 0.0
            nonempty = False
            if k == 1:
                t0, t1 = 0.0, 1.0
                for i in range(4):
                    lp = _lam(G, E, t, i, near[0])
                    lq = _lam(G, E, t, i, far[0])
                    if lp < 0.0 and lq < 0.0:
                        t0, t1 = 1.0, 0.0
                        break
                    if lp < 0.0:
                        tc = lp / (lp - lq)
                        if tc > t0:
                            t0 = tc
                    elif lq < 0.0:
                        tc = lp / (lp - lq)
                        if tc < t1:
                            t1 = tc
                if t1 > t0:
                    nonempty = True
                    for c in range(3):
                        d[c] = far[0, c] - near[0, c]
                        mid[c] = near[0, c] + 0.5 * (t0 + t1) * d[c]
                    for i in range(4):
                        lam[i] = _lam(G, E, t, i, mid)
                    for j in range(6):
                        ea, eb = _LE[j, 0], _LE[j, 1]
                        acc = 0.0
                        for c in range(3):
                            acc += d[c] * (lam[ea] * G[t, eb, c] - lam[eb] * G[t, ea, c])
                        loc[j] = (t1 - t0) * acc
            elif k == 2:
                m = 0
                Q = buf_a
                if not _separated(G[t], E[t], P, 4):
                    npos, nneg = 0, 0
                    for v in range(4):
                        sd = ((X[t, v, 0] - a[0]) * NS[0] + (X[t, v, 1] - a[1]) * NS[1]
                              + (X[t, v, 2] - a[2]) * NS[2])
                        if sd > 0.0:
                            npos += 1
                        elif sd < 0.0:
                            nneg += 1
                    if npos > 0 and nneg > 0:
                        Q, m = _clip_polygon_tet(P, 4, G[t], E[t], buf_a, buf_b)
                if m >= 3:
                    area = 0.0
                    for j in range(1, m - 1):
                        ux, uy, uz = Q[j, 0] - Q[0, 0], Q[j, 1] - Q[0, 1], Q[j, 2] - Q[0, 2]
                        vx, vy, vz = Q[j + 1, 0] - Q[0, 0], Q[j + 1, 1] - Q[0, 1], Q[j + 1, 2] - Q[0, 2]
                        nx = 0.5 * (uy * vz - uz * vy)
                        ny = 0.5 * (uz * vx - ux * vz)
                        nz = 0.5 * (ux * vy - uy * vx)
                        area += nx * NS[0] + ny * NS[1] + nz * NS[2]
                        for c in range(3):
                            ctr[c] = (Q[0, c] + Q[j, c] + Q[j + 1, c]) / 3.0
                        for i in range(4):
                            lam[i] = _lam(G, E, t, i, ctr)
                        for f in range(4):
                            fx, fy, fz = 0.0, 0.0, 0.0
                            for r in range(3):
                                p0, p1 = _FP[f, r, 0], _FP[f, r, 1]
                                cx = G[t, p0, 1] * G[t, p1, 2] - G[t, p0, 2] * G[t, p1, 1]
                                cy = G[t, p0, 2] * G[t, p1, 0] - G[t, p0, 0] * G[t, p1, 2]
                                cz = G[t, p0, 0] * G[t, p1, 1] - G[t, p0, 1] * G[t, p1, 0]
                                lv = lam[_FV[f, r]]
                                fx += lv * cx
                                fy += lv * cy
                                fz += lv * cz
                            loc[f] += 2.0 * (fx * nx + fy * ny + fz * nz)
                    if area > 0.0:
                        nonempty = True
            else:
                for v in range(4):
                    for c in range(3):
                        Tp[v, c] = X[t, v, c]
                if not (_separated(G[t], E[t], R, 6) or _separated(GS, ES, Tp, 4)):
                    for q in range(3):
                        for v in range(4):
                            for c in range(3):
                                tb_a[q, v, c] = prism0[q, v, c]
                    src, dst = tb_a, tb_b
                    nq = 3
                    for i in range(4):
                        for c in range(3):
                            gsh[c] = G[t, i, c]
                        esh = _lam(G, E, t, i, a)
                        nq = _clip_tets_by_plane(src, nq, gsh, esh, dst)
                        src, dst = dst, src
                        if nq == 0:
                            break
                    if nq > 0:
                        vol = _tets_volume(src, nq)
                        if vol > 0.0:
                            nonempty = True
                            loc[0] = orient * vol / vols[t]
            if nonempty:
                if want_matrix:
                    if count == cap:
                        cap2 = 2 * cap
                        r2 = np.empty(cap2, dtype=np.int64)
                        t2 = np.empty(cap2, dtype=np.int64)
                        l2 = np.empty((cap2, nloc))
                        r2[:cap] = rows
                        t2[:cap] = tets
                        l2[:cap] = lvals
                        rows, tets, lvals, cap = r2, t2, l2, cap2
                    rows[count] = s
                    tets[count] = t
                    for i in range(nloc):
                        lvals[count, i] = -loc[i]
                    count += 1
                else:
                    for i in range(nloc):
                        val += loc[i] * coef[t, i]
                for i in range(4):
                    nb = nbr[t, i]
                    if nb >= 0 and visited[nb] != s:
                        visited[nb] = s
                        queue[tail] = nb
                        tail += 1
        values[s - lo] = -val
    return values, rows[:count], tets[:count], lvals[:count]


def _point_simplex_distance(a, S):
    """Distances from the point a to the simplices S (n, k, 3), k = 1, 2, 3."""
    k = S.shape[1]
    if k == 1:
        return np.linalg.norm(S[:, 0] - a, axis=1)

    def seg(p, q):
        d = q - p
        t = np.clip(np.einsum("ij,ij->i", a - p, d) / np.einsum("ij,ij->i", d, d), 0.0, 1.0)
        return np.linalg.norm(p + t[:, None] * d - a, axis=1)

    if k == 2:
        return seg(S[:, 0], S[:, 1])
    p0, p1, p2 = S[:, 0], S[:, 1], S[:, 2]
    e1, e2 = p1 - p0, p2 - p0
    n = np.cross(e1, e2)
    nn = np.einsum("ij,ij->i", n, n)
    w = a - p0
    # barycentric coordinates of the projection of a onto the plane
    b1 = np.einsum("ij,ij->i", np.cross(w, e2), n) / nn
    b2 = np.einsum("ij,ij->i", np.cross(e1, w), n) / nn
    inside = (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1)
    dplane = np.abs(np.einsum("ij,ij->i", w, n)) / np.sqrt(nn)
    dedge = np.minimum(np.minimum(seg(p0, p1), seg(p1, p2)), seg(p0, p2))
    return np.where(inside, dplane, dedge)


class ConeBogovskii3D(ConePoincare3D):
    """Discrete Bogovskii operators B^1, B^2, B^3 of Section 7 on Whitney forms.

    For u with vanishing traces on the boundary (mean zero for k = 3), B^k u is
    the (k-1)-cochain (B u)(sigma) = int_{Co^S(sigma)} u - int_{Co^vee(sigma)} u
    = - int_{shadow(sigma)} u.  Under Assumption 7.6 (a on no face of the mesh)
    and for a mesh star-shaped with respect to a, B u has vanishing traces and
    B d + d B = id on these spaces (Theorems 7.8 and 7.11).

    ``apply`` and ``matrix`` take and return full-length cochains; the input is
    first restricted to vanishing traces (and mean zero for k = 3).
    """

    def __init__(self, mesh, a, threads=None):
        super().__init__(mesh, a, threads=threads, warn_coverage=False)
        t0 = time.perf_counter()
        corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
        lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
        self._R = 2.0 * np.linalg.norm(lo + corners * (hi - lo) - self.a, axis=1).max()
        from .collapse3d import _csr_adjacency
        self._stars = {
            1: _csr_adjacency(mesh.tets, mesh.num_vertices),
            2: _csr_adjacency(mesh.tet_edges, mesh.num_edges),
        }
        ft = mesh.face_tets.ravel()
        own = np.repeat(np.arange(mesh.num_faces), 2)[ft >= 0]
        self._stars[3] = (np.concatenate([[0], np.cumsum(np.bincount(own, minlength=mesh.num_faces))]),
                          ft[ft >= 0].astype(np.int64))
        self._smax = {}
        for k in (1, 2, 3):
            dist = _point_simplex_distance(self.a, self._targets(k))
            if np.any(dist <= 1e-12 * self._R):
                raise ValueError("Assumption 7.6 fails: a lies on a simplex of the mesh")
            self._smax[k] = np.maximum(self._R / dist, 2.0)
        self.setup_time += time.perf_counter() - t0

    def _restrict(self, k, u):
        u = np.array(u, dtype=float)
        if k < 3:
            mask = (self.mesh.boundary_vertices, self.mesh.boundary_edges, self.mesh.boundary_faces)[k]
            u[mask] = 0.0
        else:
            u -= u.sum() * self.mesh.volumes / self.mesh.volumes.sum()
        return u

    def _run_shadow(self, k, coef, want_matrix):
        targets = self._targets(k)
        n = len(targets)
        nchunk = max(1, min(n, 8 * self.threads))
        cuts = np.linspace(0, n, nchunk + 1).astype(np.int64)
        ptr, idx = self._stars[k]
        args = (targets, self._smax[k], self.a, self.X, self.G, self.E, self.mesh.volumes,
                self.nbr, ptr, idx, coef, want_matrix)
        jobs = [(int(cuts[i]), int(cuts[i + 1])) for i in range(nchunk) if cuts[i + 1] > cuts[i]]
        if self.threads > 1:
            with ThreadPoolExecutor(self.threads) as ex:
                return list(ex.map(lambda lh: _shadow_kernel(k, lh[0], lh[1], *args), jobs))
        return [_shadow_kernel(k, lo, hi, *args) for lo, hi in jobs]

    def apply(self, k, u):
        """The (k-1)-cochain B^k u (k = 1, 2, 3)."""
        if k not in (1, 2, 3):
            raise ValueError("k must be 1, 2 or 3")
        t0 = time.perf_counter()
        u = self._restrict(k, u)
        coef = np.ascontiguousarray(u[self.mesh.local_to_global(k)])
        res = self._run_shadow(k, coef, False)
        self.last_time = time.perf_counter() - t0
        return np.concatenate([r[0] for r in res])

    def matrix(self, k):
        """Sparse matrix of B^k on all k-cochains (compose with the restriction for V^k_0)."""
        if k not in (1, 2, 3):
            raise ValueError("k must be 1, 2 or 3")
        t0 = time.perf_counter()
        res = self._run_shadow(k, np.zeros((1, 1)), True)
        rows = np.concatenate([r[1] for r in res])
        tets = np.concatenate([r[2] for r in res])
        lv = np.concatenate([r[3] for r in res])
        nloc = lv.shape[1]
        cols = self.mesh.local_to_global(k)[tets]
        B = sp.csr_matrix((lv.ravel(), (np.repeat(rows, nloc), cols.ravel())),
                          shape=(self.mesh.num_simplices(k - 1), self.mesh.num_simplices(k)))
        self.last_time = time.perf_counter() - t0
        return B


# ======================================================================
# Lipschitz contractions (Definition 5.9): sweep along an axis, then a cone
# ======================================================================
#
# For a point a and a coordinate axis e_i, let pi(x) = x + (a_i - x_i) e_i and
#
#     Phi(x, t) = a + 2t (pi(x) - a)            for t in [0, 1/2],
#     Phi(x, t) = pi(x) + (2t - 1)(x - pi(x))   for t in [1/2, 1].
#
# Phi(x, 1) = x and Phi(x, 0) = a.  It is a Lipschitz contraction of Omega if every segment
# [pi(x), x], x in Omega, lies in Omega and {x in Omega : x_i = a_i} is star-shaped with
# respect to a (e.g. the slot domain with i = 0 and a_0 < 0.3, which is not star-shaped).
#
# After integration, Co^S(sigma) = Phi^#(L(E(sigma))) of a simplex sigma = [v_0, ..., v_m]
# is the flat chain
#
#     L[a, pi(v_0), ..., pi(v_m)] + sum_j (-1)^j L[pi(v_0), ..., pi(v_j), v_j, ..., v_m].
#
# On [0, 1/2], Phi is the straight cone over the affine image pi(sigma).  On [1/2, 1] it is
# the straight-line homotopy from pi to the identity.  Its image lies in the affine space
# spanned by sigma and e_i, of dimension m + 1, as does the extrusion E(sigma) with vertices
# (v, 0) -> pi(v), (v, 1) -> v, and both have the same boundary (by induction on m).  Hence
# they have the same integrals.
#
# Unlike the cones [a, sigma] from a point in general position, these simplices often lie in
# planes of mesh faces or along mesh edges (sweeps parallel to an axis on structured meshes
# or along flat parts of the boundary).  ``_flat_kernel`` counts every part exactly once.

@njit(cache=True)
def _separated_tol(GA, EA, PB, nb, tol):
    """True if all points PB[:nb] satisfy lambda_i < -tol for some plane i of (GA, EA)."""
    for i in range(4):
        sep = True
        for j in range(nb):
            if GA[i, 0] * PB[j, 0] + GA[i, 1] * PB[j, 1] + GA[i, 2] * PB[j, 2] + EA[i] >= -tol:
                sep = False
                break
        if sep:
            return True
    return False


@njit(cache=True)
def _clip_plane_snap(src, n, g, e, tol, dst):
    """As ``_clip_plane``, but values |g.x + e| <= tol count as 0 (on the plane).

    Vertices of a simplex that are vertices of the tetrahedron, or lie on its faces, then
    stay inside despite rounding; otherwise a rounding error eps cuts off a sliver of relative
    size eps / lambda, which is large when the simplex is nearly parallel to a face.
    """
    m = 0
    if n == 0:
        return 0
    s_prev = g[0] * src[n - 1, 0] + g[1] * src[n - 1, 1] + g[2] * src[n - 1, 2] + e
    if abs(s_prev) <= tol:
        s_prev = 0.0
    for j in range(n):
        jp = n - 1 if j == 0 else j - 1
        s = g[0] * src[j, 0] + g[1] * src[j, 1] + g[2] * src[j, 2] + e
        if abs(s) <= tol:
            s = 0.0
        in_prev, in_cur = s_prev >= 0.0, s >= 0.0
        if in_cur != in_prev:
            t = s_prev / (s_prev - s)
            for c in range(3):
                dst[m, c] = src[jp, c] + t * (src[j, c] - src[jp, c])
            m += 1
        if in_cur:
            for c in range(3):
                dst[m, c] = src[j, c]
            m += 1
        s_prev = s
    return m


@njit(cache=True)
def _clip_polygon_planes(P, n, Gt, Et, skip, shift, tol, buf_a, buf_b):
    """Clip polygon P[:n] by the half-spaces lambda_i + shift >= 0, i != skip (snapped)."""
    for i in range(n):
        for c in range(3):
            buf_a[i, c] = P[i, c]
    src, dst = buf_a, buf_b
    m = n
    for i in range(4):
        if i == skip:
            continue
        m = _clip_plane_snap(src, m, Gt[i], Et[i] + shift, tol, dst)
        src, dst = dst, src
        if m == 0:
            return src, 0
    return src, m


@njit(cache=True)
def _clip_tets_by_plane_snap(src, n, g, e, tol, dst):
    """As ``_clip_tets_by_plane``, with values |g.x + e| <= tol counted as 0."""
    m = 0
    s = np.empty(4)
    ins = np.empty(4, dtype=np.int64)
    outs = np.empty(4, dtype=np.int64)
    q1 = np.empty(3)
    q2 = np.empty(3)
    q3 = np.empty(3)
    q4 = np.empty(3)
    for q in range(n):
        nin, nout = 0, 0
        for v in range(4):
            s[v] = g[0] * src[q, v, 0] + g[1] * src[q, v, 1] + g[2] * src[q, v, 2] + e
            if abs(s[v]) <= tol:
                s[v] = 0.0
            if s[v] >= 0.0:
                ins[nin] = v
                nin += 1
            else:
                outs[nout] = v
                nout += 1
        if nin == 0:
            continue
        if nin == 4:
            for v in range(4):
                _put(dst, m, v, src[q, v])
            m += 1
            continue
        if nin == 1:
            i = ins[0]
            _put(dst, m, 0, src[q, i])
            for r in range(3):
                j = outs[r]
                t = s[i] / (s[i] - s[j])
                for c in range(3):
                    q1[c] = src[q, i, c] + t * (src[q, j, c] - src[q, i, c])
                _put(dst, m, r + 1, q1)
            m += 1
        elif nin == 3:
            l = outs[0]
            i, j, k = ins[0], ins[1], ins[2]
            ti = s[i] / (s[i] - s[l])
            tj = s[j] / (s[j] - s[l])
            tk = s[k] / (s[k] - s[l])
            for c in range(3):
                q1[c] = src[q, i, c] + ti * (src[q, l, c] - src[q, i, c])
                q2[c] = src[q, j, c] + tj * (src[q, l, c] - src[q, j, c])
                q3[c] = src[q, k, c] + tk * (src[q, l, c] - src[q, k, c])
            _put(dst, m, 0, src[q, i]); _put(dst, m, 1, src[q, j]); _put(dst, m, 2, src[q, k]); _put(dst, m, 3, q1)
            _put(dst, m + 1, 0, src[q, j]); _put(dst, m + 1, 1, src[q, k]); _put(dst, m + 1, 2, q1); _put(dst, m + 1, 3, q2)
            _put(dst, m + 2, 0, src[q, k]); _put(dst, m + 2, 1, q1); _put(dst, m + 2, 2, q2); _put(dst, m + 2, 3, q3)
            m += 3
        else:
            i, j = ins[0], ins[1]
            k, l = outs[0], outs[1]
            tik = s[i] / (s[i] - s[k])
            til = s[i] / (s[i] - s[l])
            tjk = s[j] / (s[j] - s[k])
            tjl = s[j] / (s[j] - s[l])
            for c in range(3):
                q1[c] = src[q, i, c] + tik * (src[q, k, c] - src[q, i, c])
                q2[c] = src[q, i, c] + til * (src[q, l, c] - src[q, i, c])
                q3[c] = src[q, j, c] + tjk * (src[q, k, c] - src[q, j, c])
                q4[c] = src[q, j, c] + tjl * (src[q, l, c] - src[q, j, c])
            _put(dst, m, 0, src[q, i]); _put(dst, m, 1, q1); _put(dst, m, 2, q2); _put(dst, m, 3, src[q, j])
            _put(dst, m + 1, 0, q1); _put(dst, m + 1, 1, q2); _put(dst, m + 1, 2, src[q, j]); _put(dst, m + 1, 3, q3)
            _put(dst, m + 2, 0, q2); _put(dst, m + 2, 1, src[q, j]); _put(dst, m + 2, 2, q3); _put(dst, m + 2, 3, q4)
            m += 3
    return m


@njit(cache=True, nogil=True)
def _flat_kernel(k, lo, hi, simp, seed_vertex, vptr, vidx, aseeds, X, G, E, PN, PD, vols, nbr,
                 coef, want_matrix, dtol, stol):
    """Integrals of a Whitney k-form over the oriented flat k-simplices simp[lo:hi].

    simp[s] holds the k + 1 vertices of a simplex.  The walk for simplex s starts from the
    tetrahedra aseeds (seed_vertex[s] == -1, simplices containing a), from the star
    vidx[vptr[v]:vptr[v + 1]] of the vertex v = seed_vertex[s] >= 0 of the simplex, or from
    all tetrahedra (seed_vertex[s] == -2, for testing).  dtol is a distance tolerance for
    "lies in the plane of a face".

    The pieces are cut out with the face planes PN[t, i] . x + PD[t, i] >= 0 (signed distance
    to the face opposite vertex i), which are computed once per face, so that neighbouring
    tetrahedra classify and cut a simplex at their common face identically; values within
    stol of a plane count as 0.  With the barycentric coordinates of each tetrahedron
    instead, rounding leaves gaps of relative size eps / angle where a simplex is nearly
    parallel to a face, which happens often for sweeps.

    * k = 1: the parameter intervals of the segment in all tetrahedra it meets are merged and
      every part is integrated in one tetrahedron containing it (tangential traces are
      single-valued), so segments along edges or in faces are counted once.
    * k = 2: a tetrahedron with a face in the plane of the triangle contributes the part in
      that face only if the face is on the boundary or the tetrahedron lies on the positive
      side of the triangle (normal traces are single-valued), so that each face counts once.
      The walk also passes through tetrahedra that only touch the triangle.
    * k = 3: as in ``_cone_kernel`` (all pieces are full-dimensional).

    Returns (values, coverage, rows, tets, local_vals) for the simplices lo..hi-1.
    """
    nt = X.shape[0]
    nloc = 6 if k == 1 else (4 if k == 2 else 1)
    n = hi - lo
    values = np.zeros(n)
    coverage = np.zeros(n)
    cap = max(16, 64 * n) if want_matrix else 1
    rows = np.empty(cap, dtype=np.int64)
    tets = np.empty(cap, dtype=np.int64)
    lvals = np.empty((cap, nloc))
    count = 0
    visited = -np.ones(nt, dtype=np.int64)
    queue = np.empty(nt, dtype=np.int64)
    rcap = 1024
    rec_t = np.empty(rcap, dtype=np.int64)
    rec_a = np.empty(rcap)
    rec_b = np.empty(rcap)
    P = np.empty((_MAXP, 3))
    buf_a = np.empty((_MAXP, 3))
    buf_b = np.empty((_MAXP, 3))
    tb_a = np.empty((_MAXT, 4, 3))
    tb_b = np.empty((_MAXT, 4, 3))
    S = np.empty((4, 3))
    S0 = np.empty((4, 3))
    GS = np.empty((4, 3))
    ES = np.empty(4)
    loc = np.empty(nloc)
    Tp = np.empty((4, 3))
    lam = np.empty(4)
    NS = np.zeros(3)
    nhat = np.zeros(3)
    mid = np.empty(3)
    d = np.empty(3)
    ctr = np.empty(3)
    gsh = np.empty(3)
    p0 = np.empty(3)

    for s in range(lo, hi):
        for v in range(k + 1):
            for c in range(3):
                S[v, c] = simp[s, v, c]
        for c in range(3):
            p0[c] = S[0, c]
        measure = 0.0
        orient = 1.0
        # (numerically) degenerate simplices, e.g. with repeated vertices, are skipped
        if k == 1:
            for c in range(3):
                d[c] = S[1, c] - S[0, c]
            measure = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            scale = 0.0
            for c in range(3):
                scale = max(scale, abs(S[0, c]), abs(S[1, c]))
            if measure <= 1e-14 * scale:
                measure = 0.0
        elif k == 2:
            ux, uy, uz = S[1, 0] - S[0, 0], S[1, 1] - S[0, 1], S[1, 2] - S[0, 2]
            vx, vy, vz = S[2, 0] - S[0, 0], S[2, 1] - S[0, 1], S[2, 2] - S[0, 2]
            NS[0] = 0.5 * (uy * vz - uz * vy)
            NS[1] = 0.5 * (uz * vx - ux * vz)
            NS[2] = 0.5 * (ux * vy - uy * vx)
            measure = np.sqrt(NS[0] ** 2 + NS[1] ** 2 + NS[2] ** 2)
            l2 = max(ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz)
            if measure <= 1e-12 * l2:
                measure = 0.0
            if measure > 0.0:
                for c in range(3):
                    nhat[c] = NS[c] / measure
            for v in range(3):
                for c in range(3):
                    P[v, c] = S[v, c]
        else:
            # skip (numerically) degenerate tetrahedra before inverting
            ax, ay, az = S[1, 0] - S[0, 0], S[1, 1] - S[0, 1], S[1, 2] - S[0, 2]
            bx, by, bz = S[2, 0] - S[0, 0], S[2, 1] - S[0, 1], S[2, 2] - S[0, 2]
            cx, cy, cz = S[3, 0] - S[0, 0], S[3, 1] - S[0, 1], S[3, 2] - S[0, 2]
            det0 = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
            la = np.sqrt(ax * ax + ay * ay + az * az)
            lb = np.sqrt(bx * bx + by * by + bz * bz)
            lc = np.sqrt(cx * cx + cy * cy + cz * cz)
            lmax = max(la, lb, lc)
            if abs(det0) > 1e-12 * lmax * lmax * lmax:
                det = _tet_planes(S, GS, ES)
                measure = abs(det) / 6.0
                orient = 1.0 if det > 0 else -1.0
                for v in range(4):
                    for c in range(3):
                        S0[v, c] = S[v, c] - p0[c]
        if measure <= 1e-300:
            coverage[s - lo] = 1.0  # degenerate simplex: the integral is zero
            continue
        head, tail = 0, 0
        sv = seed_vertex[s]
        if sv == -1:
            for q in range(aseeds.shape[0]):
                visited[aseeds[q]] = s
                queue[tail] = aseeds[q]
                tail += 1
        elif sv >= 0:
            for q in range(vptr[sv], vptr[sv + 1]):
                visited[vidx[q]] = s
                queue[tail] = vidx[q]
                tail += 1
        else:
            for q in range(nt):
                visited[q] = s
                queue[tail] = q
                tail += 1
        val, cov = 0.0, 0.0
        nrec = 0
        while head < tail:
            t = queue[head]
            head += 1
            touching = False
            emit = False
            for i in range(nloc):
                loc[i] = 0.0
            if k == 1:
                t0, t1 = 0.0, 1.0
                empty = False
                for i in range(4):
                    lp = PN[t, i, 0] * S[0, 0] + PN[t, i, 1] * S[0, 1] + PN[t, i, 2] * S[0, 2] + PD[t, i]
                    lq = PN[t, i, 0] * S[1, 0] + PN[t, i, 1] * S[1, 1] + PN[t, i, 2] * S[1, 2] + PD[t, i]
                    if abs(lp) <= 1e3 * stol and abs(lq) <= 1e3 * stol:
                        continue  # the segment lies in this plane (the crossing would be noise)
                    if lp < -stol and lq < -stol:
                        empty = True
                        break
                    if lp < -stol:
                        tc = lp / (lp - lq)
                        if tc > t0:
                            t0 = tc
                    elif lq < -stol:
                        tc = lp / (lp - lq)
                        if tc < t1:
                            t1 = tc
                if not empty and t1 >= t0 - 1e-8:  # generous: only decides where to walk
                    touching = True
                    if t1 > t0:
                        if nrec == rcap:
                            rcap2 = 2 * rcap
                            a2 = np.empty(rcap2, dtype=np.int64)
                            b2 = np.empty(rcap2)
                            c2 = np.empty(rcap2)
                            a2[:rcap] = rec_t
                            b2[:rcap] = rec_a
                            c2[:rcap] = rec_b
                            rec_t, rec_a, rec_b, rcap = a2, b2, c2, rcap2
                        rec_t[nrec] = t
                        rec_a[nrec] = t0
                        rec_b[nrec] = t1
                        nrec += 1
            elif k == 2:
                # signed distances of the vertices to the plane of the triangle: a face within
                # dtol of the plane is "in the plane" (tie-break below); otherwise the exact
                # signs decide whether t straddles the plane, so that thin pieces next to an
                # edge (nearly) in the plane are not lost
                npos, nneg, nzero, w = 0, 0, 0, -1
                sdw = 0.0
                for v in range(4):
                    sd = ((X[t, v, 0] - p0[0]) * nhat[0] + (X[t, v, 1] - p0[1]) * nhat[1]
                          + (X[t, v, 2] - p0[2]) * nhat[2])
                    if sd > 0.0:
                        npos += 1
                    elif sd < 0.0:
                        nneg += 1
                    if abs(sd) <= dtol:
                        nzero += 1
                    else:
                        w, sdw = v, sd
                far = nzero == 0 and (npos == 4 or nneg == 4)  # strictly on one side
                if not far and not _separated_tol(PN[t], PD[t], P, 3, stol):
                    m = 0
                    Q = buf_a
                    counted = False
                    if nzero == 3:
                        # the face opposite vertex w lies in the plane of the triangle
                        Q, m = _clip_polygon_planes(P, 3, PN[t], PD[t], w, 0.0, stol, buf_a, buf_b)
                        counted = nbr[t, w] < 0 or sdw > 0.0
                    elif npos > 0 and nneg > 0:
                        Q, m = _clip_polygon_planes(P, 3, PN[t], PD[t], -1, 0.0, stol, buf_a, buf_b)
                        counted = True
                    area = 0.0
                    if m >= 3:
                        for j in range(1, m - 1):
                            ux, uy, uz = Q[j, 0] - Q[0, 0], Q[j, 1] - Q[0, 1], Q[j, 2] - Q[0, 2]
                            vx, vy, vz = Q[j + 1, 0] - Q[0, 0], Q[j + 1, 1] - Q[0, 1], Q[j + 1, 2] - Q[0, 2]
                            nx = 0.5 * (uy * vz - uz * vy)
                            ny = 0.5 * (uz * vx - ux * vz)
                            nz = 0.5 * (ux * vy - uy * vx)
                            area += (nx * NS[0] + ny * NS[1] + nz * NS[2]) / measure
                            for c in range(3):
                                ctr[c] = (Q[0, c] + Q[j, c] + Q[j + 1, c]) / 3.0
                            for i in range(4):
                                lam[i] = _lam(G, E, t, i, ctr)
                            for f in range(4):
                                fx, fy, fz = 0.0, 0.0, 0.0
                                for r in range(3):
                                    q0, q1 = _FP[f, r, 0], _FP[f, r, 1]
                                    cx = G[t, q0, 1] * G[t, q1, 2] - G[t, q0, 2] * G[t, q1, 1]
                                    cy = G[t, q0, 2] * G[t, q1, 0] - G[t, q0, 0] * G[t, q1, 2]
                                    cz = G[t, q0, 0] * G[t, q1, 1] - G[t, q0, 1] * G[t, q1, 0]
                                    lv = lam[_FV[f, r]]
                                    fx += lv * cx
                                    fy += lv * cy
                                    fz += lv * cz
                                loc[f] += 2.0 * (fx * nx + fy * ny + fz * nz)
                    if area > 0.0:
                        touching = True
                        if counted:
                            emit = True
                            cov += area / measure
                    else:
                        Qt, mt = _clip_polygon_planes(P, 3, PN[t], PD[t], -1, 1e4 * stol, stol, buf_a, buf_b)
                        touching = mt > 0
            else:
                for v in range(4):
                    for c in range(3):
                        Tp[v, c] = X[t, v, c]
                if not (_separated_tol(PN[t], PD[t], S, 4, stol) or _separated(GS, ES, Tp, 4)):
                    for v in range(4):
                        for c in range(3):
                            tb_a[0, v, c] = S0[v, c]
                    src, dst = tb_a, tb_b
                    nq = 1
                    for i in range(4):
                        for c in range(3):
                            gsh[c] = PN[t, i, c]
                        esh = PN[t, i, 0] * p0[0] + PN[t, i, 1] * p0[1] + PN[t, i, 2] * p0[2] + PD[t, i]
                        nq = _clip_tets_by_plane_snap(src, nq, gsh, esh, stol, dst)
                        src, dst = dst, src
                        if nq == 0:
                            break
                    if nq > 0:
                        vol = _tets_volume(src, nq)
                        if vol > 0.0:
                            touching = True
                            emit = True
                            cov += vol / measure
                            loc[0] = orient * vol / vols[t]
            if emit:
                if want_matrix:
                    if count == cap:
                        cap2 = 2 * cap
                        r2 = np.empty(cap2, dtype=np.int64)
                        t2 = np.empty(cap2, dtype=np.int64)
                        l2 = np.empty((cap2, nloc))
                        r2[:cap] = rows
                        t2[:cap] = tets
                        l2[:cap] = lvals
                        rows, tets, lvals, cap = r2, t2, l2, cap2
                    rows[count] = s
                    tets[count] = t
                    for i in range(nloc):
                        lvals[count, i] = loc[i]
                    count += 1
                else:
                    for i in range(nloc):
                        val += loc[i] * coef[t, i]
            if touching:
                for i in range(4):
                    nb = nbr[t, i]
                    if nb >= 0 and visited[nb] != s:
                        visited[nb] = s
                        queue[tail] = nb
                        tail += 1
        if k == 1 and nrec > 0:
            # merge the parameter intervals; each part is integrated in one tetrahedron
            order = np.argsort(rec_a[:nrec])
            reach = 0.0
            for r in order:
                ta = rec_a[r] if rec_a[r] > reach else reach
                tb = rec_b[r]
                if tb <= ta:
                    continue
                t = rec_t[r]
                for c in range(3):
                    mid[c] = S[0, c] + 0.5 * (ta + tb) * d[c]
                for i in range(4):
                    lam[i] = _lam(G, E, t, i, mid)
                for j in range(6):
                    ea, eb = _LE[j, 0], _LE[j, 1]
                    acc = 0.0
                    for c in range(3):
                        acc += d[c] * (lam[ea] * G[t, eb, c] - lam[eb] * G[t, ea, c])
                    loc[j] = (tb - ta) * acc
                cov += tb - ta
                reach = tb
                if want_matrix:
                    if count == cap:
                        cap2 = 2 * cap
                        r2 = np.empty(cap2, dtype=np.int64)
                        t2 = np.empty(cap2, dtype=np.int64)
                        l2 = np.empty((cap2, nloc))
                        r2[:cap] = rows
                        t2[:cap] = tets
                        l2[:cap] = lvals
                        rows, tets, lvals, cap = r2, t2, l2, cap2
                    rows[count] = s
                    tets[count] = t
                    for i in range(nloc):
                        lvals[count, i] = loc[i]
                    count += 1
                else:
                    for i in range(nloc):
                        val += loc[i] * coef[t, i]
        values[s - lo] = val
        coverage[s - lo] = cov
    return values, coverage, rows[:count], tets[:count], lvals[:count]


class SweepPoincare3D(ConePoincare3D):
    """Whitney form based Poincare operators for a Lipschitz contraction (Definition 5.9).

    The contraction first moves each point parallel to the coordinate axis e_i
    (i = ``axis``) onto the plane {x_i = a_i}, and then contracts this plane to a along
    straight lines (see the comment above ``_flat_kernel``).  It applies to domains that
    are not star-shaped, e.g. the unit cube minus the slot [0.3, 1] x [0, 0.9] x
    [0.45, 0.55] with axis 0 and a_0 < 0.3.  Then d P^k + P^{k+1} d = id - pi^k with
    pi^0 w = w(a), as for ``ConePoincare3D``.

    ``coverage`` holds, for the last run, the fraction of every flat simplex found in the
    mesh; values below 1 mean that Phi leaves the mesh.
    """

    def __init__(self, mesh, a, axis=0, threads=None, warn_coverage=True, seed_all=False):
        super().__init__(mesh, a, threads=threads, warn_coverage=warn_coverage)
        t0 = time.perf_counter()
        self.axis = int(axis)
        self.seed_all = seed_all
        from .collapse3d import _csr_adjacency
        self._vstar = _csr_adjacency(mesh.tets, mesh.num_vertices)
        # faces within dtol of the plane of a triangle count as lying in it.  A larger dtol
        # moves the rounding errors of cuts at tiny angles into the tie-break, but at the price
        # of errors of the order of the angle; 1e-10 h balances both (residuals ~ 1e-8 at worst)
        self._dtol = 1e-10 * mesh.mesh_size()
        self._stol = 1e-12 * mesh.mesh_size()
        # unit normal and offset of every face, oriented towards the opposite vertex of each
        # tetrahedron (exact negatives for the two tetrahedra of an interior face)
        V = mesh.vertices[mesh.faces]
        nF = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
        nF /= np.linalg.norm(nF, axis=1)[:, None]
        dF = -np.einsum("fc,fc->f", nF, V[:, 0])
        tf = mesh.tet_faces
        side = np.sign(np.einsum("tic,tic->ti", nF[tf], self.X) + dF[tf])
        if np.any(side == 0):
            raise ValueError("degenerate tetrahedron")
        self._PN = np.ascontiguousarray(side[..., None] * nF[tf])
        self._PD = np.ascontiguousarray(side * dF[tf])
        self._chains, self._measures = {}, {}
        self.setup_time += time.perf_counter() - t0

    def _chain(self, k):
        """Flat simplices (n, k + 1, 3), signs, owners and walk seeds of the cones in degree k."""
        if k in self._chains:
            return self._chains[k]
        m = self.mesh
        V = (None, np.arange(m.num_vertices)[:, None], m.edges, m.faces)[k]
        top = m.vertices[V]                          # (n, k, 3): v_0, ..., v_{k-1}
        bot = top.copy()
        bot[:, :, self.axis] = self.a[self.axis]     # pi(v_j)
        n = len(V)
        simp, sign, owner, seedv = [], [], [], []
        if k < 3:  # the cone L[a, pi(sigma)] (degenerate for k = 3: it lies in the plane)
            S = np.empty((n, k + 1, 3))
            S[:, 0] = self.a
            S[:, 1:] = bot
            simp.append(S)
            sign.append(np.ones(n))
            owner.append(np.arange(n))
            seedv.append(np.full(n, -1))   # walk from the tetrahedra containing a
        for j in range(k):  # the extrusion: sum_j (-1)^j [pi(v_0..v_j), v_j..v_{k-1}]
            simp.append(np.concatenate([bot[:, : j + 1], top[:, j:]], axis=1))
            sign.append(np.full(n, (-1.0) ** j))
            owner.append(np.arange(n))
            seedv.append(V[:, -1])         # walk from the star of v_{k-1}
        simp = np.ascontiguousarray(np.concatenate(simp))
        sign = np.concatenate(sign)
        owner = np.concatenate(owner).astype(np.int64)
        seedv = np.concatenate(seedv).astype(np.int64)
        if self.seed_all:
            seedv[:] = -2
        E = simp[:, 1:] - simp[:, :1]
        if k == 1:
            meas = np.linalg.norm(E[:, 0], axis=1)
        elif k == 2:
            meas = 0.5 * np.linalg.norm(np.cross(E[:, 0], E[:, 1]), axis=1)
        else:
            meas = np.abs(np.einsum("ij,ij->i", E[:, 0], np.cross(E[:, 1], E[:, 2]))) / 6.0
        self._measures[k] = meas
        self._chains[k] = (simp, sign, owner, seedv)
        return self._chains[k]

    def _run(self, k, coef, want_matrix):
        simp, sign, owner, seedv = self._chain(k)
        n = len(simp)
        nchunk = max(1, min(n, 8 * self.threads))
        cuts = np.linspace(0, n, nchunk + 1).astype(np.int64)
        vptr, vidx = self._vstar
        args = (simp, seedv, vptr.astype(np.int64), vidx.astype(np.int64), self.seeds, self.X,
                self.G, self.E, self._PN, self._PD, self.mesh.volumes, self.nbr, coef, want_matrix,
                self._dtol, self._stol)
        jobs = [(int(cuts[i]), int(cuts[i + 1])) for i in range(nchunk) if cuts[i + 1] > cuts[i]]
        if self.threads > 1:
            with ThreadPoolExecutor(self.threads) as ex:
                res = list(ex.map(lambda lh: _flat_kernel(k, lh[0], lh[1], *args), jobs))
        else:
            res = [_flat_kernel(k, lo, hi, *args) for lo, hi in jobs]
        values = np.concatenate([r[0] for r in res])
        self.coverage = np.concatenate([r[1] for r in res])
        if self.warn_coverage:
            # missing (or doubly counted) measure, relative to h^k: thin slivers may have
            # large relative errors in their coverage, but negligible absolute ones
            miss = np.abs(self.coverage - 1.0) * self._measures[k]
            bad = miss > 1e-8 * self.mesh.mesh_size() ** k
            if np.any(bad):
                warnings.warn(f"{bad.sum()} simplices of the cones are not covered by the mesh "
                              f"(min coverage {self.coverage[bad].min():.6f}): Phi leaves the mesh")
        return values, res

    def apply(self, k, u):
        """The (k-1)-cochain P^k u for a k-cochain u (k = 1, 2, 3)."""
        if k not in (1, 2, 3):
            raise ValueError("k must be 1, 2 or 3")
        t0 = time.perf_counter()
        coef = np.ascontiguousarray(np.asarray(u, dtype=float)[self.mesh.local_to_global(k)])
        values, _ = self._run(k, coef, False)
        simp, sign, owner, _ = self._chain(k)
        out = np.bincount(owner, weights=sign * values, minlength=self.mesh.num_simplices(k - 1))
        self.last_time = time.perf_counter() - t0
        return out

    def matrix(self, k):
        """Sparse matrix of P^k : C^k -> C^{k-1}."""
        if k not in (1, 2, 3):
            raise ValueError("k must be 1, 2 or 3")
        t0 = time.perf_counter()
        _, res = self._run(k, np.zeros((1, 1)), True)
        simp, sign, owner, _ = self._chain(k)
        rows = np.concatenate([r[2] for r in res])
        tets = np.concatenate([r[3] for r in res])
        lv = np.concatenate([r[4] for r in res])
        del res  # the matrix has O(N^{4/3}) entries: keep the peak memory low
        lv *= sign[rows][:, None]
        nloc = lv.shape[1]
        cols = self.mesh.local_to_global(k)[tets].astype(np.int32).ravel()
        del tets
        rr = np.repeat(owner[rows].astype(np.int32), nloc)
        del rows
        P = sp.csr_matrix((lv.ravel(), (rr, cols)),
                          shape=(self.mesh.num_simplices(k - 1), self.mesh.num_simplices(k)))
        self.last_time = time.perf_counter() - t0
        return P
