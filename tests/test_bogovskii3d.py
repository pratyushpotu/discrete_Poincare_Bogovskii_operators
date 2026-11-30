import numpy as np
import pytest

from discrete_poincare.mesh3d import kuhn_cube_mesh, gmsh_box_mesh
from discrete_poincare.geometric3d import (ConeBogovskii3D, ConePoincare3D, generic_point,
                                           _cone_kernel)
from discrete_poincare.baselines3d import BStarOperator
from discrete_poincare.whitney3d import mass_matrix

MESHES = [kuhn_cube_mesh(4, perturb=0.15, seed=3), gmsh_box_mesh(0.25)]


@pytest.fixture(scope="module", params=range(len(MESHES)))
def op(request):
    mesh = MESHES[request.param]
    return mesh, ConeBogovskii3D(mesh, generic_point(mesh, [0.45, 0.55, 0.5], seed=request.param))


def _zero_trace(mesh, k, rng):
    w = rng.standard_normal(mesh.num_simplices(k))
    if k < 3:
        w[(mesh.boundary_vertices, mesh.boundary_edges, mesh.boundary_faces)[k]] = 0.0
    else:
        w -= w.sum() * mesh.volumes / mesh.volumes.sum()
    return w


def test_homotopy_formula_and_traces(op):
    mesh, B = op
    rng = np.random.default_rng(0)
    d0, d1, d2 = mesh.incidence()
    w = [_zero_trace(mesh, k, rng) for k in range(4)]
    assert np.allclose(B.apply(1, d0 @ w[0]), w[0], atol=1e-10)
    assert np.allclose(d0 @ B.apply(1, w[1]) + B.apply(2, d1 @ w[1]), w[1], atol=1e-10)
    assert np.allclose(d1 @ B.apply(2, w[2]) + B.apply(3, d2 @ w[2]), w[2], atol=1e-10)
    assert np.allclose(d2 @ B.apply(3, w[3]), w[3], atol=1e-10)
    bnd = (mesh.boundary_vertices, mesh.boundary_edges, mesh.boundary_faces)
    for k in (1, 2, 3):
        assert np.abs(B.apply(k, w[k])[bnd[k - 1]]).max() < 1e-12


def test_shadow_equals_cone_minus_big_cone(op):
    """(B u)(sigma) = int_[a,sigma] u - int_[a,sigma'] u with sigma' = a + smax (sigma - a).

    The big cone contains sigma in its interior (a degenerate configuration for the
    face-neighbour walk), so the reference integral is seeded with every tetrahedron.
    """
    mesh, B = op
    rng = np.random.default_rng(1)
    P = ConePoincare3D(mesh, B.a, warn_coverage=False)
    all_tets = np.arange(mesh.num_tets, dtype=np.int64)
    for k in (1, 2, 3):
        u = _zero_trace(mesh, k, rng)
        coef = np.ascontiguousarray(u[mesh.local_to_global(k)])
        big = B.a + B._smax[k][:, None, None] * (B._targets(k) - B.a)
        res = _cone_kernel(k, 0, len(big), np.ascontiguousarray(big), B.a, P.X, P.G, P.E,
                           mesh.volumes, P.nbr, all_tets, coef, False)
        assert np.allclose(B.apply(k, u), P.apply(k, u) - res[0], atol=1e-10)


def test_matrix_matches_apply(op):
    mesh, B = op
    rng = np.random.default_rng(2)
    for k in (1, 2, 3):
        u = _zero_trace(mesh, k, rng)
        assert np.allclose(B.matrix(k) @ u, B.apply(k, u), atol=1e-12)


def test_vs_bstar_with_boundary_conditions(op):
    mesh, B = op
    rng = np.random.default_rng(3)
    d = mesh.incidence()
    for k in (2, 3):
        u = d[k - 1] @ _zero_trace(mesh, k - 1, rng)
        b, h = B.apply(k, u), BStarOperator(mesh, k, boundary=True)(u)
        assert np.allclose(d[k - 1] @ b, u, atol=1e-10)
        M = mass_matrix(mesh, k - 1)
        assert h @ M @ h <= b @ M @ b + 1e-12


def test_assumption_on_a_is_checked():
    mesh = MESHES[0]
    v = mesh.vertices[np.argmin(np.linalg.norm(mesh.vertices - 0.5, axis=1))]
    with pytest.raises(ValueError, match="Assumption"):
        ConeBogovskii3D(mesh, v)
