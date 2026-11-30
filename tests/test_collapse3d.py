import numpy as np
import pytest

from discrete_poincare.mesh3d import kuhn_cube_mesh, gmsh_box_mesh, gmsh_cut_box_mesh
from discrete_poincare.collapse3d import CollapsePoincare3D
from discrete_poincare.baselines3d import BStarOperator
from discrete_poincare.whitney3d import mass_matrix

SLOT = [((0.3, -0.1, 0.45), (1.1, 0.9, 0.55))]  # contractible, not star-shaped
MESHES = {
    "kuhn": kuhn_cube_mesh(4, perturb=0.15, seed=3),
    "gmsh": gmsh_box_mesh(0.25),
    "slot": gmsh_cut_box_mesh(0.2, holes=SLOT),
}


@pytest.fixture(scope="module", params=list(MESHES))
def op(request):
    mesh = MESHES[request.param]
    return mesh, CollapsePoincare3D(mesh)


def test_homotopy_formula(op):
    mesh, P = op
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


def test_complex_property_and_pi(op):
    mesh, P = op
    rng = np.random.default_rng(1)
    for k in (2, 3):
        u = rng.standard_normal(mesh.num_simplices(k))
        assert np.allclose(P.apply(k - 1, P.apply(k, u)), 0, atol=1e-10)
    # pi P = 0 on C^1, since Co(a) = 0
    assert P.apply(1, rng.standard_normal(mesh.num_edges))[P.final_vertex] == 0.0


def test_transpose_and_matrix(op):
    mesh, P = op
    rng = np.random.default_rng(2)
    for k in (1, 2, 3):
        u = rng.standard_normal(mesh.num_simplices(k))
        z = rng.standard_normal(mesh.num_simplices(k - 1))
        assert np.isclose(P.apply(k, u) @ z, u @ P.apply_transpose(k, z))
        A = P.matrix(k)
        assert np.allclose(A @ u, P.apply(k, u), atol=1e-12)
        assert np.allclose(A.T @ z, P.apply_transpose(k, z), atol=1e-12)


def test_potential_vs_bstar(op):
    mesh, P = op
    rng = np.random.default_rng(3)
    d = mesh.incidence()
    u = d[1] @ rng.standard_normal(mesh.num_edges)
    p, h = P.apply(2, u), BStarOperator(mesh, 2)(u)
    assert np.allclose(d[1] @ p, u, atol=1e-10)
    M = mass_matrix(mesh, 1)
    assert h @ M @ h <= p @ M @ p + 1e-12


def test_final_vertex_choice():
    mesh = MESHES["kuhn"]
    P = CollapsePoincare3D(mesh, final_vertex=7)
    w0 = np.random.default_rng(4).standard_normal(mesh.num_vertices)
    assert np.allclose(P.apply(1, mesh.incidence()[0] @ w0), w0 - w0[7], atol=1e-10)


def test_solid_torus_is_rejected():
    mesh = gmsh_cut_box_mesh(0.25, holes=[((0.35, 0.35, -0.1), (0.65, 0.65, 1.1))])
    with pytest.raises(RuntimeError, match="stuck"):
        CollapsePoincare3D(mesh)
