"""
Simplicial cone operator from a strong collapse (Sections 5.2 and 6.3) in 3D.

A strong collapse removes a vertex v dominated by a vertex v': every maximal
simplex containing v also contains v'.  A strong collapse sequence

    X = X_m -> X_{m-1} -> ... -> X_0 = {a},  step k removes v_k (dominated by v_k'),

gives the simplicial maps r_k (v_k -> v_k', identity otherwise) and
f_m = id, f_{k-1} = r_k o f_k.  The discrete contraction on the m-step
product complex K_m is

    Psi(v, t_k) = f_k(v),

so that Psi(., 0) = f_0 = pi_C and Psi(., 1) = f_m = id (Definition 6.7).

The cone operator is Co = Psi_# o E (Definition 5.6), with E the extrusion of
Definition 6.4:
per slab [t_{s-1}, t_s], E(sigma) = sum_i (-1)^i [(v_0,t_{s-1}),...,(v_i,t_{s-1}),(v_i,t_s),...,(v_k,t_s)].
Only the slabs in which the image of some vertex of sigma moves contribute.
In those, f_{s-1} and f_s differ exactly at the vertices with image v_s.
So for a (k-1)-simplex tau = [v_0 < ... < v_{k-1}]:

    (P^k u)(tau) = u(Co(tau))
                 = sum over events s, and positions i with f_s(v_i) = v_s, of
                   (-1)^i u([f_{s-1}(v_0..v_{i-1}), v_s', v_s, f_s(v_{i+1}..v_{k-1})]),

with degenerate simplices dropped.  The image of each vertex follows its
chain of dominating vertices down to a, so the cost is proportional to the
total length of these chains.  The homotopy formula is
d P + P d = id - pi, with pi^0 u = u(a).

Strong collapsibility is a strong condition.  Kuhn (Freudenthal) grids are
strongly collapsible; typical unstructured (e.g. Delaunay) meshes are not.
The greedy removal of dominated vertices succeeds whenever the complex is
strongly collapsible, because the core of a complex is unique up to
isomorphism (Barmak and Minian, 2012).  A RuntimeError is raised otherwise.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from numba import njit

from .collapse3d import _push, _pop, _csr_adjacency


# ======================================================================
# Strong collapse
# ======================================================================

@njit(cache=True)
def _dominator(v, present, tets, faces, edges, vt_ptr, vt_idx, vf_ptr, vf_idx, ve_ptr, ve_idx,
               face_tets, ef_ptr, ef_idx, dist, count, touched):
    """A vertex dominating v in the induced subcomplex on ``present`` (nearest to the centre),
    -1 if v is not dominated, -2 if v is isolated."""
    nmax = 0
    nt = 0
    # tetrahedra containing v are maximal whenever present
    for q in range(vt_ptr[v], vt_ptr[v + 1]):
        t = vt_idx[q]
        ok = True
        for r in range(4):
            if not present[tets[t, r]]:
                ok = False
                break
        if not ok:
            continue
        nmax += 1
        for r in range(4):
            w = tets[t, r]
            if w != v:
                if count[w] == 0:
                    touched[nt] = w
                    nt += 1
                count[w] += 1
    # faces containing v that are present and not in a present tetrahedron
    for q in range(vf_ptr[v], vf_ptr[v + 1]):
        f = vf_idx[q]
        if not (present[faces[f, 0]] and present[faces[f, 1]] and present[faces[f, 2]]):
            continue
        covered = False
        for r in range(2):
            t = face_tets[f, r]
            if t >= 0 and present[tets[t, 0]] and present[tets[t, 1]] and present[tets[t, 2]] \
                    and present[tets[t, 3]]:
                covered = True
                break
        if covered:
            continue
        nmax += 1
        for r in range(3):
            w = faces[f, r]
            if w != v:
                if count[w] == 0:
                    touched[nt] = w
                    nt += 1
                count[w] += 1
    # edges containing v that are present and not in a present face
    for q in range(ve_ptr[v], ve_ptr[v + 1]):
        e = ve_idx[q]
        w = edges[e, 0] if edges[e, 1] == v else edges[e, 1]
        if not present[w]:
            continue
        covered = False
        for p in range(ef_ptr[e], ef_ptr[e + 1]):
            f = ef_idx[p]
            if present[faces[f, 0]] and present[faces[f, 1]] and present[faces[f, 2]]:
                covered = True
                break
        if covered:
            continue
        nmax += 1
        if count[w] == 0:
            touched[nt] = w
            nt += 1
        count[w] += 1
    best = -1
    if nmax == 0:
        best = -2
    else:
        bd = 1e300
        for q in range(nt):
            w = touched[q]
            if count[w] == nmax and dist[w] < bd:
                bd = dist[w]
                best = w
    for q in range(nt):
        count[touched[q]] = 0
    return best


@njit(cache=True)
def _strong_collapse(nv, tets, faces, edges, vt_ptr, vt_idx, vf_ptr, vf_idx, ve_ptr, ve_idx,
                     face_tets, ef_ptr, ef_idx, dist):
    """Greedy strong collapse, farthest dominated vertex first.

    Returns (removal order, parent, time, remaining count) with time[v] = m - (position of v
    in the removal order), time = 0 for the final vertex.
    """
    present = np.ones(nv, dtype=np.bool_)
    parent = -np.ones(nv, dtype=np.int64)
    order = np.empty(nv, dtype=np.int64)
    count = np.zeros(nv, dtype=np.int64)
    touched = np.empty(nv, dtype=np.int64)
    cap = nv + 2 * edges.shape[0] + 16
    keys = np.empty(cap)
    items = np.empty(cap, dtype=np.int64)
    n = 0
    for v in range(nv):
        n = _push(keys, items, n, -dist[v], v)
    remaining = nv
    m = 0
    while n > 0 and remaining > 1:
        v, n = _pop(keys, items, n)
        if not present[v]:
            continue
        w = _dominator(v, present, tets, faces, edges, vt_ptr, vt_idx, vf_ptr, vf_idx, ve_ptr,
                       ve_idx, face_tets, ef_ptr, ef_idx, dist, count, touched)
        if w < 0:
            continue
        present[v] = False
        parent[v] = w
        order[m] = v
        m += 1
        remaining -= 1
        # the maximal simplices of the neighbours of v may have changed
        for q in range(ve_ptr[v], ve_ptr[v + 1]):
            e = ve_idx[q]
            u = edges[e, 0] if edges[e, 1] == v else edges[e, 1]
            if present[u] and n < cap:
                n = _push(keys, items, n, -dist[u], u)
    time = np.zeros(nv, dtype=np.int64)
    for q in range(m):
        time[order[q]] = m - q
    return order[:m], parent, time, remaining


# ======================================================================
# Cone integrals Co = Psi_# o E
# ======================================================================

@njit(cache=True, inline="always")
def _key(w, nv, k):
    if k == 1:
        return w[0] * nv + w[1]
    return (w[0] * nv + w[1]) * nv + w[2]


@njit(cache=True)
def _lookup(W, kk, nv, edge_keys, face_keys, face_tets, tets, tet_sign):
    """Index and orientation sign (relative to the stored one) of the oriented simplex W[:kk+1].

    Returns (-1, 0) for degenerate W.
    """
    S = np.empty(4, dtype=np.int64)
    n = kk + 1
    for i in range(n):
        S[i] = W[i]
    sign = 1
    for i in range(1, n):  # insertion sort with parity
        j = i
        while j > 0 and S[j - 1] > S[j]:
            S[j - 1], S[j] = S[j], S[j - 1]
            sign = -sign
            j -= 1
    for i in range(1, n):
        if S[i] == S[i - 1]:
            return -1, 0
    if kk == 1:
        key = S[0] * nv + S[1]
        idx = np.searchsorted(edge_keys, key)
        if idx >= len(edge_keys) or edge_keys[idx] != key:
            raise RuntimeError("image of the extrusion is not an edge of the mesh")
        return idx, sign
    if kk == 2:
        key = (S[0] * nv + S[1]) * nv + S[2]
        idx = np.searchsorted(face_keys, key)
        if idx >= len(face_keys) or face_keys[idx] != key:
            raise RuntimeError("image of the extrusion is not a face of the mesh")
        return idx, sign
    key = (S[1] * nv + S[2]) * nv + S[3]
    f = np.searchsorted(face_keys, key)
    if f < len(face_keys) and face_keys[f] == key:
        for r in range(2):
            t = face_tets[f, r]
            if t >= 0 and tets[t, 0] == S[0]:
                return t, sign * tet_sign[t]
    raise RuntimeError("image of the extrusion is not a tetrahedron of the mesh")


@njit(cache=True, nogil=True)
def _cone_terms(k, lo, hi, simplices, parent, time, a, nv, edge_keys, face_keys, face_tets, tets,
                tet_sign, u, want_matrix):
    """(P^k u)(tau) for tau = simplices[lo:hi] (each sorted, k vertices), or the matrix triplets."""
    n = hi - lo
    out = np.zeros(n)
    cap = max(16, 8 * n) if want_matrix else 1
    rows = np.empty(cap, dtype=np.int64)
    cols = np.empty(cap, dtype=np.int64)
    vals = np.empty(cap)
    cnt = 0
    cur = np.empty(4, dtype=np.int64)
    W = np.empty(4, dtype=np.int64)
    for s in range(lo, hi):
        for j in range(k):
            cur[j] = simplices[s, j]
        acc = 0.0
        while True:
            # next event: the current image removed latest in the collapse
            tmax = 0
            for j in range(k):
                if time[cur[j]] > tmax:
                    tmax = time[cur[j]]
            if tmax == 0:
                break
            w = -1
            for j in range(k):
                if time[cur[j]] == tmax:
                    w = cur[j]
                    break
            wp = parent[w]
            for i in range(k):
                if cur[i] != w:
                    continue
                # W = [f_{s-1}(v_0..v_{i-1}), w', w, f_s(v_{i+1}..v_{k-1})]
                for j in range(i):
                    W[j] = wp if cur[j] == w else cur[j]
                W[i] = wp
                W[i + 1] = w
                for j in range(i + 1, k):
                    W[j + 1] = cur[j]
                idx, sg = _lookup(W, k, nv, edge_keys, face_keys, face_tets, tets, tet_sign)
                if idx < 0:
                    continue
                coef = float(sg) * (1.0 if i % 2 == 0 else -1.0)
                if want_matrix:
                    if cnt == cap:
                        cap2 = 2 * cap
                        r2 = np.empty(cap2, dtype=np.int64)
                        c2 = np.empty(cap2, dtype=np.int64)
                        v2 = np.empty(cap2)
                        r2[:cap] = rows
                        c2[:cap] = cols
                        v2[:cap] = vals
                        rows, cols, vals, cap = r2, c2, v2, cap2
                    rows[cnt] = s
                    cols[cnt] = idx
                    vals[cnt] = coef
                    cnt += 1
                else:
                    acc += coef * u[idx]
            for j in range(k):
                if cur[j] == w:
                    cur[j] = wp
        out[s - lo] = acc
    return out, rows[:cnt], cols[:cnt], vals[:cnt]


# ======================================================================
# Python interface
# ======================================================================

class StrongCollapsePoincare3D:
    """Discrete Poincare operators from the discrete contraction of a strong collapse.

    Parameters
    ----------
    mesh : TetMesh (must be strongly collapsible)
    center : dominated vertices farthest from ``center`` are removed first, and each is
             mapped to its dominating vertex nearest to ``center`` (default: vertex barycenter)
    threads : worker threads for ``apply``
    """

    def __init__(self, mesh, center=None, threads=None):
        t0 = time.perf_counter()
        self.mesh = mesh
        nv = mesh.num_vertices
        if nv >= 2_000_000:
            raise ValueError("face keys would overflow int64 (nv >= 2e6)")
        X = mesh.vertices
        self.center = X.mean(axis=0) if center is None else np.asarray(center, float)
        dist = np.linalg.norm(X - self.center, axis=1)
        self.threads = threads or os.cpu_count() or 1
        vt_ptr, vt_idx = _csr_adjacency(mesh.tets, nv)
        vf_ptr, vf_idx = _csr_adjacency(mesh.faces, nv)
        ve_ptr, ve_idx = _csr_adjacency(mesh.edges, nv)
        ef_ptr, ef_idx = _csr_adjacency(mesh.face_edges, mesh.num_edges)
        order, parent, tm, remaining = _strong_collapse(
            nv, mesh.tets, mesh.faces, mesh.edges, vt_ptr, vt_idx, vf_ptr, vf_idx, ve_ptr, ve_idx,
            mesh.face_tets, ef_ptr, ef_idx, dist)
        if remaining != 1:
            raise RuntimeError(f"strong collapse got stuck with {remaining} vertices left: the "
                               "complex is not strongly collapsible")
        self.removal_order, self.parent, self.time = order, parent, tm
        self.final_vertex = int(np.flatnonzero(tm == 0)[0])
        # depth of each vertex in the domination tree (length of its image trajectory)
        depth = np.zeros(nv, dtype=np.int64)
        for v in order[::-1]:  # parents are removed later, i.e. appear later in ``order``
            depth[v] = depth[parent[v]] + 1
        self.depth = depth
        self._edge_keys = mesh.edges[:, 0] * nv + mesh.edges[:, 1]
        self._face_keys = (mesh.faces[:, 0] * nv + mesh.faces[:, 1]) * nv + mesh.faces[:, 2]
        self.setup_time = time.perf_counter() - t0
        self.last_time = None

    def _simplices(self, k):
        m = self.mesh
        return np.ascontiguousarray((None, np.arange(m.num_vertices)[:, None], m.edges, m.faces)[k])

    def _run(self, k, u, want_matrix):
        S = self._simplices(k)
        n = len(S)
        nchunk = max(1, min(n, 8 * self.threads))
        cuts = np.linspace(0, n, nchunk + 1).astype(np.int64)
        m = self.mesh
        args = (S, self.parent, self.time, self.final_vertex, m.num_vertices, self._edge_keys,
                self._face_keys, m.face_tets, m.tets, m.tet_sign, u, want_matrix)
        jobs = [(int(cuts[i]), int(cuts[i + 1])) for i in range(nchunk) if cuts[i + 1] > cuts[i]]
        if self.threads > 1:
            with ThreadPoolExecutor(self.threads) as ex:
                return list(ex.map(lambda lh: _cone_terms(k, lh[0], lh[1], *args), jobs))
        return [_cone_terms(k, lo, hi, *args) for lo, hi in jobs]

    def apply(self, k, u):
        """The (k-1)-cochain P^k u for a k-cochain u (k = 1, 2, 3)."""
        if k not in (1, 2, 3):
            raise ValueError("k must be 1, 2 or 3")
        t0 = time.perf_counter()
        res = self._run(k, np.ascontiguousarray(u, dtype=float), False)
        self.last_time = time.perf_counter() - t0
        return np.concatenate([r[0] for r in res])

    def matrix(self, k):
        """Sparse matrix of P^k : C^k -> C^{k-1}."""
        res = self._run(k, np.zeros(1), True)
        rows = np.concatenate([r[1] for r in res])
        cols = np.concatenate([r[2] for r in res])
        vals = np.concatenate([r[3] for r in res])
        return sp.csr_matrix((vals, (rows, cols)),
                             shape=(self.mesh.num_simplices(k - 1), self.mesh.num_simplices(k)))

    def evaluate_0form_at_a(self, w0):
        """pi^0 w0 = w0(a), the value at the final vertex."""
        return float(np.asarray(w0)[self.final_vertex])
