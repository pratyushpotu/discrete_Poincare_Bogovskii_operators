"""
Global reference operator: the potential of smallest L^2 norm on the Whitney complex.

This is the operator H of (8.1) in Section 8 of the paper, which is characterized
by the discrete Hodge decomposition (Arnold, Falk and Winther, Bull. AMS 2010,
Section 3.3).  For u in V_h^k it defines H^k u in V_h^{k-1} by

    (d H^k u, d v')  = (u, d v')   for all v' in V_h^{k-1},          (8.1a)
    (H^k u, z)       = 0           for all z in Z V_h^{k-1}  (closed). (8.1b)

On a domain with trivial cohomology the family H is a discrete Poincare
operator,

    d H^k + H^{k+1} d = id - pi^k,

where pi^0 is the L^2 projection onto constants and pi^k = 0 for k >= 1.
With ``boundary=True`` the problem is posed on the spaces with vanishing
traces (and mean zero for k = 3), and d H + H d = id holds there.  For exact
data u = d w, H u is the preimage of u with minimal L^2 norm.

Formulations (all give the same H u)
-------------------------------------
k = 1   Neumann (Dirichlet with boundary) Laplacian; (8.1b) means mean zero.
k = 2   "hodge":   mixed Hodge-Laplace form (Arnold, Falk and Winther 2010),
                   [[C^T M2 C, M1 G], [G^T M1, -M0]]; nonsingular.
        "kikuchi": multiplier in V_h^0 for (8.1b), as in the mixed formulation of
                   magnetostatics of Kikuchi (1989); zero (2,2) block, multiplier
                   pinned at one vertex.
k = 3   "dual":    [[M2, D^T M3], [M3 D, 0]], multiplier in V_h^3 enforcing
                   d v = u, the mixed method of Raviart and Thomas (1977)
                   (smallest system; default).
        "hodge":   [[D^T M3 D, M2 C], [C^T M2, -M1]], mixed Hodge-Laplace form.

Solvers
-------
"direct":    sparse LU (PARDISO through pypardiso if installed, else SuperLU).
"iterative": k = 1 CG with smoothed-aggregation AMG (pyamg);
             k = 2, 3 MINRES with the block-diagonal Riesz-map preconditioner
             (H(d)-Riesz blocks by sparse LU, H^1 block by AMG, L^2 block by
             its diagonal); see Mardal and Winther, Numer. Linear Algebra Appl.
             18 (2011) 1-40.
"""

import time
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .whitney3d import mass_matrix


# ----------------------------------------------------------------------
# Linear algebra helpers
# ----------------------------------------------------------------------

def available_direct_backends():
    out = ["superlu"]
    try:
        import pypardiso  # noqa: F401
        out.insert(0, "pardiso")
    except ImportError:
        pass
    return out


def _upper_with_diagonal(A):
    """Upper triangle in CSR with every diagonal entry stored (as PARDISO requires)."""
    n = A.shape[0]
    T = sp.triu(A, format="coo")
    rows = np.concatenate([T.row, np.arange(n)])
    cols = np.concatenate([T.col, np.arange(n)])
    vals = np.concatenate([T.data, np.zeros(n)])
    U = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    U.sort_indices()
    return U


# PARDISO parameters (1-based, as in the MKL documentation): METIS ordering, up to 10
# refinement steps, scaling and symmetric weighted matching, Bunch-Kaufman pivoting.
_PARDISO_IPARM = {1: 1, 2: 2, 8: 10, 10: 8, 11: 1, 13: 1, 21: 1, 35: 0}


def _ruiz_kernel(indptr, indices, data, iterations, tol):
    n = len(indptr) - 1
    d = np.ones(n)
    r = np.empty(n)
    for _ in range(iterations):
        worst = 0.0
        for i in range(n):
            m = 0.0
            for p in range(indptr[i], indptr[i + 1]):
                v = abs(data[p]) * d[indices[p]]
                if v > m:
                    m = v
            m *= d[i]
            r[i] = np.sqrt(m) if m > 0 else 1.0
            dev = abs(r[i] - 1.0)
            if dev > worst:
                worst = dev
        for i in range(n):
            d[i] /= r[i]
        if worst < tol:
            break
    return d


try:  # compiled when numba is available (it is a dependency of the 3D modules)
    from numba import njit as _njit
    _ruiz_kernel = _njit(cache=True)(_ruiz_kernel)
except ImportError:  # pragma: no cover
    pass


def ruiz_equilibration(A, iterations=10, tol=0.1):
    """Symmetric diagonal scaling d such that diag(d) A diag(d) has rows of max-norm ~ 1 (Ruiz)."""
    A = sp.csr_matrix(A)
    return _ruiz_kernel(A.indptr.astype(np.int64), A.indices.astype(np.int64),
                        A.data.astype(float), iterations, tol)


class DirectSolver:
    """Factorize once, solve many times, and never return an inaccurate solution silently.

    ``kind`` is "spd" (Cholesky), "symmetric" (symmetric indefinite,
    Bunch-Kaufman pivoting) or "general".  Safeguards:

    1. The matrix is equilibrated symmetrically (Ruiz) before factorization.
       PARDISO's perturbed pivots can make the saddle-point systems unsolvable
       otherwise (Kuhn grid n = 24, k = 3: relative residual 1e9).
    2. A test solve follows the factorization.  If it fails, the matrix is
       refactorized without equilibration (on some platforms that is the
       configuration that works), and if that fails too a RuntimeError is raised.
    3. Each solve is refined while the residual decreases.  It is accepted when
       the relative residual is at most ``accept_tol``; otherwise a short GMRES,
       preconditioned by the factorization, is tried, and a RuntimeError is
       raised if the residual stays above ``fail_tol``.

    ``last_residual``, ``refinement_steps``, ``perturbed_pivots``, ``attempts`` and
    ``equilibrated`` are recorded.  PARDISO keeps its factorization in memory until it is
    released, which ``free`` does, and which happens when the solver is deleted.
    """

    def __init__(self, A, backend="auto", kind="general", refine_tol=1e-12, accept_tol=1e-10,
                 fail_tol=1e-8, max_refine=10, equilibrate=True, verify=True, regularize=None,
                 delta=1e-8):
        A = sp.csr_matrix(A)
        # regularize: signs (+1 / -1 / 0) per unknown; the factorized matrix is the
        # (equilibrated) matrix plus delta * diag(signs), which makes a saddle-point
        # matrix quasi-definite (no zero pivots); refinement uses the original matrix.
        self._reg = None if regularize is None else delta * np.asarray(regularize, float)
        if backend == "auto":
            backend = available_direct_backends()[0]
        self.backend, self.kind = backend, kind
        self.refine_tol, self.accept_tol, self.fail_tol = refine_tol, accept_tol, fail_tol
        self.max_refine = max_refine
        self.refinement_steps = 0
        self.last_residual = 0.0
        self.attempts = 0
        options = [equilibrate, not equilibrate] if verify else [equilibrate]
        errors = []
        for eq in options:
            self.attempts += 1
            self._factorize(A, eq)
            if not verify:
                return
            b = np.random.default_rng(12345).standard_normal(A.shape[0])
            try:
                self.solve(b)
                return
            except RuntimeError as err:
                errors.append(f"equilibrate={eq}: {err}")
        raise RuntimeError("direct factorization failed: " + "; ".join(errors))

    def free(self):
        """Release the memory of the PARDISO factorization (MKL keeps it until released)."""
        ps = getattr(self, "_ps", None)
        self._ps = None
        if ps is not None:
            try:
                ps.free_memory(everything=True)
            except Exception:  # e.g. at interpreter shutdown
                pass

    def __del__(self):
        self.free()

    def _factorize(self, A, equilibrate):
        self.free()  # a previous attempt
        self.equilibrated = equilibrate
        self.perturbed_pivots = 0
        self._d = ruiz_equilibration(A) if equilibrate else np.ones(A.shape[0])
        Dg = sp.diags(self._d)
        self._As = (Dg @ A @ Dg).tocsr()
        self._As.sort_indices()
        F = self._As if self._reg is None else (self._As + sp.diags(self._reg)).tocsr()
        F.sort_indices()
        if self.backend == "pardiso":
            import pypardiso
            mtype = {"spd": 2, "symmetric": -2, "general": 11}[self.kind]
            self._ps = pypardiso.PyPardisoSolver(mtype=mtype)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for i, v in _PARDISO_IPARM.items():
                    self._ps.set_iparm(i, v)
                if self.kind == "general" or self._reg is not None:
                    self._ps.set_iparm(10, 13)
            self._Ap = F if self.kind == "general" else _upper_with_diagonal(F)
            self._ps.factorize(self._Ap)
            self.perturbed_pivots = int(self._ps.iparm[13])
        elif self.backend == "superlu":
            if self.kind == "general":
                self._lu = spla.splu(F.tocsc(), permc_spec="MMD_AT_PLUS_A")
            else:
                # SPD, or symmetric and quasi-definite after the regularization: pivoting on
                # the diagonal keeps the symmetric fill-reducing ordering (with partial
                # pivoting the fill, time and memory grow by large factors on these
                # saddle-point systems); the refinement in ``solve`` restores the accuracy
                self._lu = spla.splu(F.tocsc(), permc_spec="MMD_AT_PLUS_A",
                                     diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        else:
            raise ValueError(f"unknown direct backend {self.backend!r}")

    def _solve_scaled(self, b):
        b = np.ascontiguousarray(b, dtype=float)
        if self.backend == "pardiso":
            return self._ps.solve(self._Ap, b)
        return self._lu.solve(b)

    def solve(self, b):
        bs = self._d * np.asarray(b, dtype=float)
        nb = np.linalg.norm(bs)
        self.refinement_steps = 0
        if nb == 0:
            self.last_residual = 0.0
            return np.zeros_like(bs)
        As = self._As
        y = self._solve_scaled(bs)
        res = np.linalg.norm(bs - As @ y) / nb
        for _ in range(self.max_refine):
            if not res > self.refine_tol:
                break
            y_new = y + self._solve_scaled(bs - As @ y)
            res_new = np.linalg.norm(bs - As @ y_new) / nb
            if not res_new < res:
                break
            y, res = y_new, res_new
            self.refinement_steps += 1
        if not res <= self.accept_tol:
            M = spla.LinearOperator(As.shape, matvec=self._solve_scaled, dtype=float)
            y2, _ = spla.gmres(As, bs, x0=y, rtol=self.refine_tol, restart=20, maxiter=5, M=M)
            res2 = np.linalg.norm(bs - As @ y2) / nb
            if res2 < res:
                y, res = y2, res2
        self.last_residual = float(res)
        if not res <= self.fail_tol:
            raise RuntimeError(f"relative residual {res:.1e} after refinement and GMRES "
                               f"({self.perturbed_pivots} perturbed pivots, backend {self.backend})")
        return self._d * y


def _amg(A):
    try:
        import pyamg
    except ImportError as err:
        raise ImportError("the iterative solver for H needs PyAMG: pip install pyamg") from err
    return pyamg.smoothed_aggregation_solver(sp.csr_matrix(A), symmetry="symmetric")


class _BlockDiagonal(spla.LinearOperator):
    def __init__(self, solves, sizes):
        n = int(sum(sizes))
        super().__init__(dtype=float, shape=(n, n))
        self._solves = solves
        self._cuts = np.cumsum([0] + list(sizes))

    def _matvec(self, x):
        x = np.ravel(x)
        return np.concatenate([s(x[a:b]) for s, a, b in
                               zip(self._solves, self._cuts[:-1], self._cuts[1:])])


# ----------------------------------------------------------------------
# The operator H of (8.1)
# ----------------------------------------------------------------------

class BStarOperator:
    """H^k : V_h^k -> V_h^{k-1}, the potential of smallest L^2 norm, by a global solve of (8.1).

    Parameters
    ----------
    mesh : TetMesh
    k : 1, 2 or 3
    boundary : pose the problem on the spaces with vanishing traces
    form : see module docstring ("hodge" for k = 2, "dual" for k = 3 by default)
    solver : "direct" or "iterative"
    backend : direct solver backend ("auto", "pardiso", "superlu")
    rtol, maxiter : iterative solver parameters

    Input and output are full-length coefficient vectors (with ``boundary=True``
    the boundary entries of the output are zero and those of the input are ignored).
    ``setup_time`` (assembly + factorization) and ``last_solve_time`` are recorded.
    """

    def __init__(self, mesh, k, boundary=False, form=None, solver="direct", backend="auto",
                 rtol=1e-10, maxiter=2000):
        if k not in (1, 2, 3):
            raise ValueError("k must be 1, 2 or 3")
        if mesh.euler_characteristic() != 1:
            warnings.warn("Euler characteristic != 1: the domain is not contractible and "
                          "harmonic forms are not accounted for.")
        self.mesh, self.k, self.boundary = mesh, k, boundary
        self.form = form or {1: "laplace", 2: "hodge", 3: "dual"}[k]
        self.solver, self.backend, self.rtol, self.maxiter = solver, backend, rtol, maxiter
        self.iterations = None
        self.last_solve_time = None
        t0 = time.perf_counter()
        self._idx = [mesh.interior(j) if boundary else np.arange(mesh.num_simplices(j))
                     for j in range(4)]
        self.solver_used = solver
        try:
            getattr(self, f"_setup_k{k}")()
        except RuntimeError as err:
            if solver != "direct" or self.form == "kikuchi":
                raise
            # the direct factorization failed: solve the same problem with MINRES and the
            # block-diagonal Riesz-map preconditioner (SPD factorizations and AMG only)
            warnings.warn(f"problem (8.1) (k={k}): direct solver failed ({err}); using MINRES")
            self.solver = "iterative"
            self.solver_used = "iterative (fallback)"
            getattr(self, f"_setup_k{k}")()
        self.setup_time = time.perf_counter() - t0

    # ----------------------------------------------------------- helpers
    def _M(self, j):
        return mass_matrix(self.mesh, j, boundary=self.boundary)

    def _d(self, j):
        return self.mesh.d(j, boundary=self.boundary)

    def _restrict(self, u, j):
        u = np.asarray(u, dtype=float)
        if len(u) == len(self._idx[j]):
            return u
        return u[self._idx[j]]

    def _extend(self, v, j):
        if not self.boundary:
            return v
        out = np.zeros(self.mesh.num_simplices(j))
        out[self._idx[j]] = v
        return out

    # ----------------------------------------------------------- k = 1
    def _setup_k1(self):
        M0, M1, G = self._M(0), self._M(1), self._d(0)
        A = (G.T @ M1 @ G).tocsr()
        self._rhs_op = (G.T @ M1).tocsr()
        self._ones_M0 = None if self.boundary else M0 @ np.ones(M0.shape[0])
        # Natural case: pin vertex 0 (SPD system), then remove the mean (exact).
        Ar = A if self.boundary else A[1:, 1:]
        if self.solver == "direct":
            self._lin = DirectSolver(Ar, self.backend, kind="spd")
        else:
            self._ml = _amg(Ar)

    def _apply_k1(self, u):
        b = self._rhs_op @ u
        if not self.boundary:
            b = b[1:]
        if self.solver == "direct":
            v = self._lin.solve(b)
        else:
            res = []
            v = self._ml.solve(b, tol=self.rtol, accel="cg", maxiter=self.maxiter, residuals=res)
            self.iterations = len(res) - 1
        if not self.boundary:
            v = np.concatenate([[0.0], v])
        if not self.boundary:
            w = self._ones_M0
            v = v - (w @ v) / w.sum()
        return v

    # ----------------------------------------------------------- k = 2
    def _setup_k2(self):
        M0, M1, M2 = self._M(0), self._M(1), self._M(2)
        G, C = self._d(0), self._d(1)
        A = (C.T @ M2 @ C).tocsr()
        B = (M1 @ G).tocsr()
        self._rhs_op = (C.T @ M2).tocsr()
        ne, nv = A.shape[0], M0.shape[0]
        self._n = (ne, nv)
        if self.form == "hodge":
            K = sp.bmat([[A, B], [B.T, -M0]], format="csr")
        elif self.form == "kikuchi":
            if self.solver != "direct":
                raise ValueError("the Kikuchi form is only implemented with the direct solver")
            if self.boundary:
                K = sp.bmat([[A, B], [B.T, None]], format="csr")
            else:  # pin the multiplier at vertex 0
                K = sp.bmat([[A, B[:, 1:]], [B[:, 1:].T, None]], format="csr")
        else:
            raise ValueError(f"unknown form {self.form!r} for k = 2")
        self._K = K
        if self.solver == "direct":
            # quasi-definite regularization: +delta on the (semidefinite) potential block,
            # -delta on a zero multiplier block
            signs = np.concatenate([np.ones(ne), -np.ones(K.shape[0] - ne) if self.form == "kikuchi"
                                    else np.zeros(K.shape[0] - ne)])
            self._lin = DirectSolver(K, self.backend, kind="symmetric", regularize=signs)
        else:
            RV = DirectSolver(A + M1, self.backend, kind="spd")
            Pl = _amg(G.T @ M1 @ G + M0).aspreconditioner(cycle="V")
            self._prec = _BlockDiagonal([RV.solve, Pl.matvec], [ne, nv])

    def _apply_k2(self, u):
        ne = self._n[0]
        b = np.concatenate([self._rhs_op @ u, np.zeros(self._K.shape[0] - ne)])
        return self._solve_saddle(b)[:ne]

    # ----------------------------------------------------------- k = 3
    def _setup_k3(self):
        mesh = self.mesh
        M1, M2, M3 = self._M(1), self._M(2), self._M(3)
        C, D = self._d(1), self._d(2)
        nf, nt = M2.shape[0], M3.shape[0]
        self._n = (nf, nt)
        if self.form == "dual":
            B = (M3 @ D).tocsr()  # (div v, q) for q in V^3
            if self.boundary:  # constant multipliers are in the kernel: drop one row
                B = B[:-1]
            K = sp.bmat([[M2, B.T], [B, None]], format="csr")
            self._rhs_op = M3[:B.shape[0]] if self.boundary else M3
        elif self.form == "hodge":
            A = (D.T @ M3 @ D).tocsr()
            B = (M2 @ C).tocsr()
            K = sp.bmat([[A, B], [B.T, -M1]], format="csr")
            self._rhs_op = (D.T @ M3).tocsr()
        else:
            raise ValueError(f"unknown form {self.form!r} for k = 3")
        self._K = K
        self._volumes = mesh.volumes
        if self.solver == "direct":
            if self.form == "dual":  # M2 is SPD; the multiplier block is zero
                signs = np.concatenate([np.zeros(nf), -np.ones(K.shape[0] - nf)])
            else:  # D^T M3 D is semidefinite; -M1 is negative definite
                signs = np.concatenate([np.ones(nf), np.zeros(K.shape[0] - nf)])
            self._lin = DirectSolver(K, self.backend, kind="symmetric", regularize=signs)
        else:
            RV = DirectSolver(D.T @ M3 @ D + M2, self.backend, kind="spd")
            if self.form == "dual":
                dg = M3.diagonal()[:K.shape[0] - nf]
                self._prec = _BlockDiagonal([RV.solve, lambda x: x / dg],
                                            [nf, K.shape[0] - nf])
            else:
                RL = DirectSolver(C.T @ M2 @ C + M1, self.backend, kind="spd")
                self._prec = _BlockDiagonal([RV.solve, RL.solve], [nf, K.shape[0] - nf])

    def _apply_k3(self, u):
        nf = self._n[0]
        if self.boundary:  # V^3 with boundary conditions = mean-zero forms: project
            u = u - u.sum() * self._volumes / self._volumes.sum()
        if self.form == "dual":
            b = np.concatenate([np.zeros(nf), self._rhs_op @ u])
        else:
            b = np.concatenate([self._rhs_op @ u, np.zeros(self._K.shape[0] - nf)])
        return self._solve_saddle(b)[:nf]

    # ----------------------------------------------------------- common
    def _solve_saddle(self, b):
        if self.solver == "direct":
            return self._lin.solve(b)
        counter = []
        x, info = spla.minres(self._K, b, rtol=self.rtol, maxiter=self.maxiter, M=self._prec,
                              callback=lambda xk: counter.append(1))
        self.iterations = len(counter)
        if info != 0:
            warnings.warn(f"MINRES did not converge (info={info})")
        return x

    def __call__(self, u):
        t0 = time.perf_counter()
        u = self._restrict(u, self.k)
        v = getattr(self, f"_apply_k{self.k}")(u)
        self.last_solve_time = time.perf_counter() - t0
        return self._extend(v, self.k - 1)

    # ----------------------------------------------------------- transpose
    def transpose(self, z):
        """H^T z (Euclidean transpose on coefficient vectors), one solve with the same matrix."""
        z = self._restrict(z, self.k - 1)
        y = getattr(self, f"_transpose_k{self.k}")(np.asarray(z, dtype=float))
        return self._extend(y, self.k)

    def _transpose_k1(self, z):
        if not self.boundary:
            w = self._ones_M0
            z = (z - w * (z.sum() / w.sum()))[1:]
        if self.solver == "direct":
            x = self._lin.solve(z)
        else:
            x = self._ml.solve(z, tol=self.rtol, accel="cg", maxiter=self.maxiter)
        if not self.boundary:
            x = np.concatenate([[0.0], x])
        return self._rhs_op.T @ x

    def _transpose_k2(self, z):
        ne = self._n[0]
        y = self._solve_saddle(np.concatenate([z, np.zeros(self._K.shape[0] - ne)]))
        return self._rhs_op.T @ y[:ne]

    def _transpose_k3(self, z):
        nf = self._n[0]
        y = self._solve_saddle(np.concatenate([z, np.zeros(self._K.shape[0] - nf)]))
        out = self._rhs_op.T @ (y[nf:] if self.form == "dual" else y[:nf])
        if self.boundary:  # adjoint of the projection onto mean zero
            out = out - (self._volumes @ out) / self._volumes.sum()
        return out


def minimal_norm_potential(mesh, k, v, boundary=False, **kwargs):
    """Map any potential v in V_h^{k-1} of u = d v to the potential of smallest norm H^k u.

    Uses the homotopy formula: H^k d v = v - d H^{k-1} v (minus the mean for k = 1).
    For k = 2 this needs only the scalar problem H^1, so an explicit potential
    plus one Poisson solve gives the minimal-norm potential.  Returns (H^k u, op)
    where op is the operator used (for timings), or None for k = 1.
    """
    v = np.asarray(v, dtype=float)
    if k == 1:
        if boundary:
            return v.copy(), None
        w = mass_matrix(mesh, 0) @ np.ones(mesh.num_vertices)
        return v - (w @ v) / w.sum(), None
    op = BStarOperator(mesh, k - 1, boundary=boundary, **kwargs)
    return v - mesh.incidence()[k - 2] @ op(v), op
