import numpy as np
import pytest

from discrete_poincare.mesh3d import kuhn_cube_mesh, gmsh_box_mesh
from discrete_poincare.whitney3d import mass_matrix
from discrete_poincare.baselines3d import (BStarOperator, minimal_norm_potential,
                                           available_direct_backends)

MESHES = [kuhn_cube_mesh(4, perturb=0.15, seed=3), gmsh_box_mesh(0.3)]


def _random(mesh, k, rng, boundary=False):
    w = rng.standard_normal(mesh.num_simplices(k))
    if boundary:
        if k < 3:
            mask = (mesh.boundary_vertices, mesh.boundary_edges, mesh.boundary_faces)[k]
            w[mask] = 0.0
        else:
            w -= w.sum() * mesh.volumes / mesh.volumes.sum()
    return w


@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("boundary", [False, True])
def test_homotopy_formula(mesh, boundary):
    rng = np.random.default_rng(0)
    d0, d1, d2 = mesh.incidence()
    H = {k: BStarOperator(mesh, k, boundary=boundary) for k in (1, 2, 3)}
    w0 = _random(mesh, 0, rng, boundary)
    if boundary:
        expected = w0
    else:
        m = mass_matrix(mesh, 0) @ np.ones(mesh.num_vertices)
        expected = w0 - (m @ w0) / m.sum()
    assert np.allclose(H[1](d0 @ w0), expected, atol=1e-9)
    w1 = _random(mesh, 1, rng, boundary)
    assert np.allclose(d0 @ H[1](w1) + H[2](d1 @ w1), w1, atol=1e-9)
    w2 = _random(mesh, 2, rng, boundary)
    assert np.allclose(d1 @ H[2](w2) + H[3](d2 @ w2), w2, atol=1e-9)
    w3 = _random(mesh, 3, rng, boundary)
    assert np.allclose(d2 @ H[3](w3), w3, atol=1e-9)


@pytest.mark.parametrize("boundary", [False, True])
def test_orthogonality_and_minimal_norm(boundary):
    mesh = MESHES[1]
    rng = np.random.default_rng(1)
    d = mesh.incidence()
    for k in (1, 2, 3):
        Hk = BStarOperator(mesh, k, boundary=boundary)
        w = _random(mesh, k - 1, rng, boundary)
        v = Hk(d[k - 1] @ w)
        M = mass_matrix(mesh, k - 1)
        # (3.6b): orthogonal to closed forms
        if k == 1:
            if not boundary:
                assert abs(v @ (M @ np.ones(len(v)))) < 1e-10
        else:
            z = d[k - 2] @ _random(mesh, k - 2, rng, boundary)
            assert abs(v @ (M @ z)) < 1e-9 * np.sqrt(v @ M @ v) * np.sqrt(z @ M @ z)
        # minimal norm among preimages
        assert v @ (M @ v) <= w @ (M @ w) + 1e-12
        assert np.allclose(d[k - 1] @ v, d[k - 1] @ w, atol=1e-9)


@pytest.mark.parametrize("boundary", [False, True])
def test_formulations_agree(boundary):
    mesh = MESHES[0]
    rng = np.random.default_rng(2)
    u2 = _random(mesh, 2, rng, boundary)
    a = BStarOperator(mesh, 2, boundary, form="hodge")(u2)
    b = BStarOperator(mesh, 2, boundary, form="kikuchi")(u2)
    assert np.allclose(a, b, atol=1e-9)
    u3 = _random(mesh, 3, rng, boundary)
    a = BStarOperator(mesh, 3, boundary, form="dual")(u3)
    b = BStarOperator(mesh, 3, boundary, form="hodge")(u3)
    assert np.allclose(a, b, atol=1e-9)


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_iterative_matches_direct(k, boundary):
    pytest.importorskip("pyamg")
    mesh = MESHES[1]
    rng = np.random.default_rng(3)
    u = _random(mesh, k, rng, boundary)
    a = BStarOperator(mesh, k, boundary, solver="direct")(u)
    it = BStarOperator(mesh, k, boundary, solver="iterative", rtol=1e-12)
    b = it(u)
    assert np.linalg.norm(a - b) <= 1e-7 * np.linalg.norm(a)
    assert it.iterations is not None and it.iterations < 200


def test_backends_agree():
    backends = available_direct_backends()
    if len(backends) < 2:
        pytest.skip("only one direct backend available")
    mesh = MESHES[1]
    u = np.random.default_rng(4).standard_normal(mesh.num_faces)
    vals = [BStarOperator(mesh, 2, backend=b)(u) for b in backends]
    assert np.allclose(vals[0], vals[1], atol=1e-10)


@pytest.mark.parametrize("boundary", [False, True])
def test_minimal_norm_from_any_potential(boundary):
    mesh = MESHES[1]
    rng = np.random.default_rng(5)
    d = mesh.incidence()
    for k in (1, 2, 3):
        vp = _random(mesh, k - 1, rng, boundary)
        ref = BStarOperator(mesh, k, boundary)(d[k - 1] @ vp)
        got, _ = minimal_norm_potential(mesh, k, vp, boundary=boundary)
        assert np.allclose(got, ref, atol=1e-9)


def test_direct_solver_raises_instead_of_returning_garbage():
    import scipy.sparse as sp
    from discrete_poincare.baselines3d import DirectSolver
    A = sp.diags([1.0, 1.0, 1e-30])  # numerically singular
    A = sp.csr_matrix(A)
    A[2, 2] = 0.0
    A.eliminate_zeros()
    A = A + sp.csr_matrix(([0.0], ([2], [2])), shape=(3, 3))
    with pytest.raises((RuntimeError, ValueError, Exception)):
        DirectSolver(A, kind="symmetric").solve(np.array([1.0, 1.0, 1.0]))


def test_kuhn24_k3_regression():
    """Without equilibration PARDISO returned garbage here (relative residual 1e9)."""
    from discrete_poincare.mesh3d import kuhn_cube_mesh
    mesh = kuhn_cube_mesh(24)
    H = BStarOperator(mesh, 3)
    rng = np.random.default_rng(7)
    w = rng.standard_normal(mesh.num_faces)
    d2 = mesh.incidence()[2]
    v = H(d2 @ w)
    assert np.allclose(d2 @ v, d2 @ w, atol=1e-10 * np.abs(d2 @ w).max())
    M = mass_matrix(mesh, 2)
    assert v @ (M @ v) <= w @ (M @ w)
    assert H._lin.last_residual < 1e-12


def test_regularized_factorization_has_no_perturbed_pivots():
    from discrete_poincare.mesh3d import kuhn_cube_mesh
    mesh = kuhn_cube_mesh(8)
    for k in (2, 3):
        H = BStarOperator(mesh, k)
        assert H._lin.perturbed_pivots == 0
        u = mesh.incidence()[k - 1] @ np.random.default_rng(k).standard_normal(mesh.num_simplices(k - 1))
        H(u)
        assert H._lin.last_residual < 1e-12


def test_minres_fallback_when_direct_solver_fails(monkeypatch):
    pytest.importorskip("pyamg")
    import discrete_poincare.baselines3d as B
    mesh = MESHES[0]
    rng = np.random.default_rng(11)
    d = mesh.incidence()
    ref = {k: B.BStarOperator(mesh, k) for k in (2, 3)}
    real = B.DirectSolver

    class Failing(real):
        def __init__(self, A, *args, kind="general", **kw):
            if kind == "symmetric":
                raise RuntimeError("simulated failure")
            super().__init__(A, *args, kind=kind, **kw)

    monkeypatch.setattr(B, "DirectSolver", Failing)
    for k in (2, 3):
        with pytest.warns(UserWarning, match="using MINRES"):
            H = B.BStarOperator(mesh, k)
        assert H.solver_used == "iterative (fallback)"
        u = d[k - 1] @ rng.standard_normal(mesh.num_simplices(k - 1))
        assert np.allclose(H(u), ref[k](u), atol=1e-7 * np.abs(ref[k](u)).max())
