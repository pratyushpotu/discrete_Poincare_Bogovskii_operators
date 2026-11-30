"""
Collapse-based cone operator (Definition 4.3) and its discrete Poincare operator in 3D.

A collapse sequence X = X_m -> ... -> X_0 = {a} of the tetrahedral complex is
computed greedily in three phases:

1. tetrahedra with a free face;
2. faces with a free edge;
3. edges with a free vertex.

The cone operator of Definition 4.3 is

    Co(a) = 0,   Co(sigma_j) = 0,   Co(tau_j) = sigma_j - Co(boundary(sigma_j) - tau_j),

with sigma_j oriented so that tau_j has coefficient +1 in its boundary.  It
satisfies  boundary Co + Co boundary = id - eps_a.  Its dual
P^k = Co_{k-1}^T : C^k -> C^{k-1} satisfies

    d P^k + P^{k+1} d = id - pi^k,   pi^0 u = u(a),  pi^k = 0 for k >= 1,

and P P = 0 (the complex property, Remark 3.10).

P^k u is computed by back substitution in O(N): with c_j and s_rho the
coefficients of tau_j and rho in the boundary of sigma_j (stored orientations),

    (P u)(tau_j) = c_j ( u(sigma_j) - sum_{rho != tau_j} s_rho (P u)(rho) ),

running over the pairs in the order of the expansion (the reverse of the
collapse order).  This is the back substitution of Pitassi et al. (2022,
Algorithm 1) for the acyclic matching given by the collapse sequence.  The
transpose is the corresponding forward sweep.

Collapse order
--------------
In each phase, the collapses are performed from the outside in: among the
available pairs, the one whose removed simplex sigma_j is farthest from
``center`` comes first (binary heap).  This is the operator P_C of Section 8
of the paper.  The final vertex a is ``final_vertex`` (default: the vertex
nearest to ``center``).  The greedy algorithm can in principle get stuck on a
collapsible complex.  A RuntimeError is raised then, and also when the complex
is not collapsible (for example for a solid torus).
"""

import time

import numpy as np
import scipy.sparse as sp
from numba import njit

from .mesh3d import FACE_EDGE_SIGNS


# ======================================================================
# Binary heap (min-heap on float keys)
# ======================================================================

@njit(cache=True)
def _push(keys, items, n, key, item):
    i = n
    keys[i] = key
    items[i] = item
    while i > 0:
        p = (i - 1) // 2
        if keys[p] <= keys[i]:
            break
        keys[p], keys[i] = keys[i], keys[p]
        items[p], items[i] = items[i], items[p]
        i = p
    return n + 1


@njit(cache=True)
def _pop(keys, items, n):
    item = items[0]
    n -= 1
    keys[0] = keys[n]
    items[0] = items[n]
    i = 0
    while True:
        l = 2 * i + 1
        r = l + 1
        m = i
        if l < n and keys[l] < keys[m]:
            m = l
        if r < n and keys[r] < keys[m]:
            m = r
        if m == i:
            break
        keys[m], keys[i] = keys[i], keys[m]
        items[m], items[i] = items[i], items[m]
        i = m
    return item, n


# ======================================================================
# Collapse phases
# ======================================================================

@njit(cache=True)
def _collapse_tets(tet_faces, face_tets, tet_key):
    """Phase 1: remove (tet, free face) pairs, smallest ``tet_key`` first.

    Returns (sigma, tau, count, face_present)."""
    nt = tet_faces.shape[0]
    nf = face_tets.shape[0]
    tet_present = np.ones(nt, dtype=np.bool_)
    face_present = np.ones(nf, dtype=np.bool_)
    cnt = np.empty(nf, dtype=np.int64)
    for f in range(nf):
        cnt[f] = 2 if face_tets[f, 1] >= 0 else 1
    keys = np.empty(nf + 16)
    items = np.empty(nf + 16, dtype=np.int64)
    n = 0
    for f in range(nf):
        if cnt[f] == 1:
            n = _push(keys, items, n, tet_key[face_tets[f, 0]], f)
    sig = np.empty(nt, dtype=np.int64)
    tau = np.empty(nt, dtype=np.int64)
    m = 0
    while n > 0:
        f, n = _pop(keys, items, n)
        if not face_present[f] or cnt[f] != 1:
            continue
        t = face_tets[f, 0]
        if t < 0 or not tet_present[t]:
            t = face_tets[f, 1]
        sig[m] = t
        tau[m] = f
        m += 1
        tet_present[t] = False
        face_present[f] = False
        for i in range(4):
            g = tet_faces[t, i]
            if g == f:
                continue
            cnt[g] -= 1
            if cnt[g] == 1 and face_present[g]:
                t2 = face_tets[g, 0]
                if t2 < 0 or not tet_present[t2]:
                    t2 = face_tets[g, 1]
                n = _push(keys, items, n, tet_key[t2], g)
    return sig[:m], tau[:m], m, face_present


@njit(cache=True)
def _collapse_faces(face_edges, edge_ptr, edge_faces, face_present, face_key):
    """Phase 2: remove (face, free edge) pairs among the faces left by phase 1."""
    nf = face_edges.shape[0]
    ne = edge_ptr.shape[0] - 1
    edge_present = np.ones(ne, dtype=np.bool_)
    cnt = np.zeros(ne, dtype=np.int64)
    nfp = 0
    for f in range(nf):
        if face_present[f]:
            nfp += 1
            for i in range(3):
                cnt[face_edges[f, i]] += 1
    keys = np.empty(ne + 16)
    items = np.empty(ne + 16, dtype=np.int64)
    n = 0
    for e in range(ne):
        if cnt[e] == 1:
            key = 0.0
            for q in range(edge_ptr[e], edge_ptr[e + 1]):
                if face_present[edge_faces[q]]:
                    key = face_key[edge_faces[q]]
                    break
            n = _push(keys, items, n, key, e)
    sig = np.empty(nfp, dtype=np.int64)
    tau = np.empty(nfp, dtype=np.int64)
    m = 0
    while n > 0:
        e, n = _pop(keys, items, n)
        if not edge_present[e] or cnt[e] != 1:
            continue
        f = -1
        for q in range(edge_ptr[e], edge_ptr[e + 1]):
            if face_present[edge_faces[q]]:
                f = edge_faces[q]
                break
        sig[m] = f
        tau[m] = e
        m += 1
        face_present[f] = False
        edge_present[e] = False
        for i in range(3):
            g = face_edges[f, i]
            if g == e:
                continue
            cnt[g] -= 1
            if cnt[g] == 1 and edge_present[g]:
                key = 0.0
                for q in range(edge_ptr[g], edge_ptr[g + 1]):
                    if face_present[edge_faces[q]]:
                        key = face_key[edge_faces[q]]
                        break
                n = _push(keys, items, n, key, g)
    return sig[:m], tau[:m], m, nfp, edge_present


@njit(cache=True)
def _collapse_edges(edges, vert_ptr, vert_edges, edge_present, edge_key, final_vertex):
    """Phase 3: remove (edge, free vertex) pairs until only ``final_vertex`` is left."""
    ne = edges.shape[0]
    nv = vert_ptr.shape[0] - 1
    vert_present = np.ones(nv, dtype=np.bool_)
    cnt = np.zeros(nv, dtype=np.int64)
    nep = 0
    for e in range(ne):
        if edge_present[e]:
            nep += 1
            cnt[edges[e, 0]] += 1
            cnt[edges[e, 1]] += 1
    keys = np.empty(nv + 16)
    items = np.empty(nv + 16, dtype=np.int64)
    n = 0
    for v in range(nv):
        if cnt[v] == 1 and v != final_vertex:
            key = 0.0
            for q in range(vert_ptr[v], vert_ptr[v + 1]):
                if edge_present[vert_edges[q]]:
                    key = edge_key[vert_edges[q]]
                    break
            n = _push(keys, items, n, key, v)
    sig = np.empty(nv, dtype=np.int64)
    tau = np.empty(nv, dtype=np.int64)
    m = 0
    while n > 0:
        v, n = _pop(keys, items, n)
        if not vert_present[v] or cnt[v] != 1:
            continue
        e = -1
        for q in range(vert_ptr[v], vert_ptr[v + 1]):
            if edge_present[vert_edges[q]]:
                e = vert_edges[q]
                break
        w = edges[e, 1] if edges[e, 0] == v else edges[e, 0]
        sig[m] = e
        tau[m] = v
        m += 1
        edge_present[e] = False
        vert_present[v] = False
        cnt[w] -= 1
        if cnt[w] == 1 and w != final_vertex:
            key = 0.0
            for q in range(vert_ptr[w], vert_ptr[w + 1]):
                if edge_present[vert_edges[q]]:
                    key = edge_key[vert_edges[q]]
                    break
            n = _push(keys, items, n, key, w)
    return sig[:m], tau[:m], m, nep


# ======================================================================
# Back substitution (apply P), forward sweep (apply P^T), explicit rows
# ======================================================================

@njit(cache=True)
def _apply(u, sig, tau, c, rho, s, n_out):
    x = np.zeros(n_out)
    for j in range(len(tau) - 1, -1, -1):
        acc = u[sig[j]]
        for r in range(rho.shape[1]):
            acc -= s[j, r] * x[rho[j, r]]
        x[tau[j]] = c[j] * acc
    return x


@njit(cache=True)
def _apply_T(z, sig, tau, c, rho, s, n_out):
    xb = z.copy()
    y = np.zeros(n_out)
    for j in range(len(tau)):
        g = c[j] * xb[tau[j]]
        y[sig[j]] += g
        for r in range(rho.shape[1]):
            xb[rho[j, r]] -= g * s[j, r]
    return y


@njit(cache=True)
def _rows(sig, tau, c, rho, s, n_rows, n_cols):
    """CSR rows of P (row tau_j = coefficients of the chain Co(tau_j))."""
    m = len(tau)
    start = -np.ones(n_rows, dtype=np.int64)
    length = np.zeros(n_rows, dtype=np.int64)
    cap = 16 * m + 16
    idx = np.empty(cap, dtype=np.int64)
    val = np.empty(cap)
    top = 0
    acc = np.zeros(n_cols)
    mark = np.zeros(n_cols, dtype=np.bool_)
    touched = np.empty(n_cols, dtype=np.int64)
    for j in range(m - 1, -1, -1):
        nt = 0
        cj = c[j]
        col = sig[j]
        acc[col] += cj
        if not mark[col]:
            mark[col] = True
            touched[nt] = col
            nt += 1
        for r in range(rho.shape[1]):
            q = rho[j, r]
            if start[q] < 0:
                continue
            fac = -cj * s[j, r]
            for p in range(start[q], start[q] + length[q]):
                i = idx[p]
                acc[i] += fac * val[p]
                if not mark[i]:
                    mark[i] = True
                    touched[nt] = i
                    nt += 1
        if top + nt > cap:
            while top + nt > cap:
                cap *= 2
            idx2 = np.empty(cap, dtype=np.int64)
            val2 = np.empty(cap)
            idx2[:top] = idx[:top]
            val2[:top] = val[:top]
            idx, val = idx2, val2
        row = tau[j]
        start[row] = top
        cnt = 0
        for q in range(nt):
            i = touched[q]
            if acc[i] != 0.0:
                idx[top + cnt] = i
                val[top + cnt] = acc[i]
                cnt += 1
            acc[i] = 0.0
            mark[i] = False
        length[row] = cnt
        top += cnt
    return start, length, idx[:top], val[:top]


# ======================================================================
# Python interface
# ======================================================================

def _csr_adjacency(pairs, n):
    """CSR adjacency from objects (rows of ``pairs``) to their entries in [0, n)."""
    k = pairs.shape[1]
    flat = pairs.ravel()
    owner = np.repeat(np.arange(len(pairs)), k)
    order = np.argsort(flat, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(flat, minlength=n))]).astype(np.int64)
    return ptr, owner[order].astype(np.int64)


class CollapsePoincare3D:
    """Discrete Poincare operators P^1, P^2, P^3 from a collapse sequence of the mesh.

    This is the operator P_C of Section 8 of the paper: the combinatorial
    operator of Definition 3.4 with the cone operator of Definition 4.3, for a
    greedy collapse sequence that removes simplices from the outside in.

    Parameters
    ----------
    mesh : TetMesh (must be collapsible)
    center : point used to order the collapses (default: barycenter of the vertices)
    final_vertex : the vertex a the complex is collapsed to (default: nearest to center)
    """

    def __init__(self, mesh, center=None, final_vertex=None):
        t0 = time.perf_counter()
        self.mesh = mesh
        X = mesh.vertices
        self.center = X.mean(axis=0) if center is None else np.asarray(center, float)
        if final_vertex is None:
            final_vertex = int(np.argmin(np.linalg.norm(X - self.center, axis=1)))
        self.final_vertex = int(final_vertex)

        def key(k):  # outside in: larger distance first (min-heap on -distance)
            return -np.linalg.norm(mesh.barycenters(k) - self.center, axis=1)

        # phase 1: tetrahedra
        s1, t1, m1, face_present = _collapse_tets(mesh.tet_faces, mesh.face_tets, key(3))
        if m1 != mesh.num_tets:
            raise RuntimeError(f"collapse got stuck in phase 1: {mesh.num_tets - m1} tetrahedra "
                               "left (the complex may not be collapsible)")
        # phase 2: faces
        eptr, efaces = _csr_adjacency(mesh.face_edges, mesh.num_edges)
        s2, t2, m2, nfp, edge_present = _collapse_faces(mesh.face_edges, eptr, efaces,
                                                        face_present.copy(), key(2))
        if m2 != nfp:
            raise RuntimeError(f"collapse got stuck in phase 2: {nfp - m2} faces left "
                               "(the complex may not be collapsible)")
        # phase 3: edges
        vptr, vedges = _csr_adjacency(mesh.edges, mesh.num_vertices)
        s3, t3, m3, nep = _collapse_edges(mesh.edges, vptr, vedges, edge_present.copy(), key(1),
                                          self.final_vertex)
        if m3 != nep or m3 != mesh.num_vertices - 1:
            raise RuntimeError(f"collapse got stuck in phase 3: {nep - m3} edges left "
                               "(the complex is not collapsible to a point)")
        self.pairs = {3: (s1, t1), 2: (s2, t2), 1: (s3, t3)}

        # signs: c = coefficient of tau in the boundary of sigma, rho / s for the other faces
        self._data = {}
        # k = 3: sigma tets, tau faces
        loc = np.argmax(mesh.tet_faces[s1] == t1[:, None], axis=1)
        signs = mesh.tet_sign[s1][:, None] * np.array([1.0, -1.0, 1.0, -1.0])[None, :]
        others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[loc]
        r = np.arange(m1)[:, None]
        self._data[3] = (s1, t1, signs[r[:, 0], loc], mesh.tet_faces[s1][r, others],
                         signs[r, others], mesh.num_faces)
        # k = 2: sigma faces, tau edges
        loc = np.argmax(mesh.face_edges[s2] == t2[:, None], axis=1)
        others = np.array([[1, 2], [0, 2], [0, 1]])[loc]
        r = np.arange(m2)[:, None]
        self._data[2] = (s2, t2, FACE_EDGE_SIGNS[loc], mesh.face_edges[s2][r, others],
                         FACE_EDGE_SIGNS[others], mesh.num_edges)
        # k = 1: sigma edges, tau vertices
        first = mesh.edges[s3, 0] == t3
        c = np.where(first, -1.0, 1.0)
        other = np.where(first, mesh.edges[s3, 1], mesh.edges[s3, 0])
        self._data[1] = (s3, t3, c, other[:, None], -c[:, None], mesh.num_vertices)
        self._data = {k: tuple(np.ascontiguousarray(a) if isinstance(a, np.ndarray) else a
                               for a in v) for k, v in self._data.items()}
        self.setup_time = time.perf_counter() - t0
        self.last_time = None

    def apply(self, k, u):
        """The (k-1)-cochain P^k u for a k-cochain u (k = 1, 2, 3)."""
        t0 = time.perf_counter()
        sig, tau, c, rho, s, n_out = self._data[k]
        x = _apply(np.ascontiguousarray(u, dtype=float), sig, tau, c, rho, s, n_out)
        self.last_time = time.perf_counter() - t0
        return x

    def apply_transpose(self, k, z):
        """(P^k)^T z for a (k-1)-cochain z."""
        sig, tau, c, rho, s, _ = self._data[k]
        return _apply_T(np.ascontiguousarray(z, dtype=float), sig, tau, c, rho, s,
                        self.mesh.num_simplices(k))

    def matrix(self, k):
        """Sparse matrix of P^k : C^k -> C^{k-1} (row tau = the chain Co(tau))."""
        sig, tau, c, rho, s, n_out = self._data[k]
        start, length, idx, val = _rows(sig, tau, c, rho, s, n_out, self.mesh.num_simplices(k))
        indptr = np.concatenate([[0], np.cumsum(length)])
        # rows were stored in processing order; gather them in row order
        st = np.where(start >= 0, start, 0)
        perm = np.arange(indptr[-1]) + np.repeat(st - indptr[:-1], length)
        P = sp.csr_matrix((val[perm], idx[perm], indptr), shape=(n_out, self.mesh.num_simplices(k)))
        P.sort_indices()
        return P

    def evaluate_0form_at_a(self, w0):
        """pi^0 w0 = w0(a), the value at the final vertex."""
        return float(np.asarray(w0)[self.final_vertex])
