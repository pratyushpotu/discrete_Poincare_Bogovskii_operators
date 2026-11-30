import warnings

import numpy as np
import pytest

from discrete_poincare.mesh3d import kuhn_cube_mesh, gmsh_box_mesh, gmsh_cut_box_mesh
from discrete_poincare import whitney3d as W
from discrete_poincare.geometric3d import ConePoincare3D, generic_point
from discrete_poincare.baselines3d import BStarOperator

MESHES = [kuhn_cube_mesh(4, perturb=0.15, seed=3), kuhn_cube_mesh(3), gmsh_box_mesh(0.3)]


@pytest.fixture(scope="module", params=range(len(MESHES)))
def setup(request):
    mesh = MESHES[request.param]
    a = generic_point(mesh, [0.43, 0.52, 0.47], seed=request.param)
    return mesh, ConePoincare3D(mesh, a)


def test_homotopy_formula(setup):
    mesh, P = setup
    rng = np.random.default_rng(0)
    d0, d1, d2 = mesh.incidence()
    w0 = rng.standard_normal(mesh.num_vertices)
    assert np.allclose(P.apply(1, d0 @ w0), w0 - P.evaluate_0form_at_a(w0), atol=1e-10)
    w1 = rng.standard_normal(mesh.num_edges)
    assert np.allclose(d0 @ P.apply(1, w1) + P.apply(2, d1 @ w1), w1, atol=1e-10)
    w2 = rng.standard_normal(mesh.num_faces)
    assert np.allclose(d1 @ P.apply(2, w2) + P.apply(3, d2 @ w2), w2, atol=1e-10)
    w3 = rng.standard_normal(mesh.num_tets)
    assert np.allclose(d2 @ P.apply(3, w3), w3, atol=1e-10)
    assert np.allclose(P.coverage, 1.0, atol=1e-9)


def test_constant_forms_exact(setup):
    mesh, P = setup
    a = P.a
    c = np.array([0.3, -1.1, 0.8])
    const = lambda x: np.tile(c, (len(x), 1))
    X = mesh.vertices
    # k = 1: int_{a -> v} c . dl = c . (v - a)
    assert np.allclose(P.apply(1, W.de_rham(mesh, 1, const)), (X - a) @ c, atol=1e-12)
    # k = 2: flux of c through [a, x0, x1] = c . N
    E = X[mesh.edges]
    N = 0.5 * np.cross(E[:, 0] - a, E[:, 1] - a)
    assert np.allclose(P.apply(2, W.de_rham(mesh, 2, const)), N @ c, atol=1e-12)
    # k = 3: constant density rho over [a, x0, x1, x2] = rho * signed volume
    F = X[mesh.faces]
    vol = np.einsum("ij,ij->i", F[:, 0] - a, np.cross(F[:, 1] - a, F[:, 2] - a)) / 6
    rho = 1.7
    assert np.allclose(P.apply(3, W.de_rham(mesh, 3, lambda x: rho * np.ones(len(x)))),
                       rho * vol, atol=1e-12)


def test_matrix_matches_apply(setup):
    mesh, P = setup
    rng = np.random.default_rng(1)
    for k in (1, 2, 3):
        u = rng.standard_normal(mesh.num_simplices(k))
        A = P.matrix(k)
        assert A.shape == (mesh.num_simplices(k - 1), mesh.num_simplices(k))
        assert np.allclose(A @ u, P.apply(k, u), atol=1e-12)


def test_potential_differs_from_bstar_by_closed_form(setup):
    mesh, P = setup
    rng = np.random.default_rng(2)
    d = mesh.incidence()
    for k in (2, 3):
        u = d[k - 1] @ rng.standard_normal(mesh.num_simplices(k - 1))
        diff = P.apply(k, u) - BStarOperator(mesh, k)(u)
        assert np.allclose(d[k - 1] @ diff, 0, atol=1e-9)
        # and the potential of smallest norm H has smaller norm
        M = W.mass_matrix(mesh, k - 1)
        h = BStarOperator(mesh, k)(u)
        p = P.apply(k, u)
        assert h @ M @ h <= p @ M @ p + 1e-12


def test_not_star_shaped_is_detected():
    # slot domain: the slot blocks the view from a to part of the mesh
    mesh = gmsh_cut_box_mesh(0.2, holes=[((0.3, -0.1, 0.45), (1.1, 0.9, 0.55))])
    a = generic_point(mesh, [0.2, 0.5, 0.2])
    P = ConePoincare3D(mesh, a)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        P.apply(1, np.zeros(mesh.num_edges))
    assert any("not covered" in str(r.message) for r in rec)
    assert P.coverage.min() < 1 - 1e-6


def test_parallel_matches_serial(setup):
    mesh, P = setup
    u = np.random.default_rng(3).standard_normal(mesh.num_faces)
    Ps = ConePoincare3D(mesh, P.a, threads=1)
    assert np.allclose(P.apply(2, u), Ps.apply(2, u), atol=1e-14)


def test_point_close_to_a_vertex():
    # tiny pieces near the apex must not stop the walk (regression test)
    mesh = gmsh_box_mesh(0.15)
    v = mesh.vertices[np.argmin(np.linalg.norm(mesh.vertices - 0.5, axis=1))]
    P = ConePoincare3D(mesh, generic_point(mesh, v, rel=1e-4))
    rng = np.random.default_rng(4)
    d0, d1, d2 = mesh.incidence()
    w2 = rng.standard_normal(mesh.num_faces)
    assert np.allclose(d1 @ P.apply(2, w2) + P.apply(3, d2 @ w2), w2, atol=1e-9)
    assert np.allclose(P.coverage, 1.0, atol=1e-9)
