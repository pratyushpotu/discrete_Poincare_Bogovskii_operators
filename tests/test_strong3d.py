import numpy as np
import pytest

from discrete_poincare.mesh3d import kuhn_cube_mesh, kuhn_voxel_mesh, gmsh_box_mesh
from discrete_poincare.strong3d import StrongCollapsePoincare3D
from discrete_poincare.baselines3d import BStarOperator
from discrete_poincare.whitney3d import mass_matrix


def _slot():
    m = np.ones((6, 6, 6), bool)
    m[2:, :4, 2:4] = False  # slot: contractible, not star-shaped
    return m


MESHES = {
    "kuhn": kuhn_cube_mesh(4),
    "kuhn-perturbed": kuhn_cube_mesh(5, perturb=0.15, seed=2),
    "slot": kuhn_voxel_mesh(_slot(), h=1 / 6),
}


@pytest.fixture(scope="module", params=list(MESHES))
def op(request):
    mesh = MESHES[request.param]
    return mesh, StrongCollapsePoincare3D(mesh)


def test_homotopy_formula(op):
    mesh, P = op
    rng = np.random.default_rng(0)
    d0, d1, d2 = mesh.incidence()
    w0 = rng.standard_normal(mesh.num_vertices)
    assert np.allclose(P.apply(1, d0 @ w0), w0 - P.evaluate_0form_at_a(w0), atol=1e-12)
    w1 = rng.standard_normal(mesh.num_edges)
    assert np.allclose(d0 @ P.apply(1, w1) + P.apply(2, d1 @ w1), w1, atol=1e-12)
    w2 = rng.standard_normal(mesh.num_faces)
    assert np.allclose(d1 @ P.apply(2, w2) + P.apply(3, d2 @ w2), w2, atol=1e-12)
    w3 = rng.standard_normal(mesh.num_tets)
    assert np.allclose(d2 @ P.apply(3, w3), w3, atol=1e-12)


def test_matrix_matches_apply(op):
    mesh, P = op
    rng = np.random.default_rng(1)
    for k in (1, 2, 3):
        u = rng.standard_normal(mesh.num_simplices(k))
        assert np.allclose(P.matrix(k) @ u, P.apply(k, u), atol=1e-12)


def test_pi_P_vanishes_and_entries_are_integers(op):
    mesh, P = op
    A = P.matrix(1)
    assert A[P.final_vertex].nnz == 0  # Co(a) = 0
    for k in (1, 2, 3):
        vals = P.matrix(k).data
        assert np.allclose(vals, np.round(vals))  # a chain map of integer chains


def test_one_step_chain_is_domination_path(op):
    mesh, P = op
    # P^1 u (v) = sum of u over the edges [parent(w), w] along the domination path of v
    v = int(np.argmax(P.depth))
    path, w = [], v
    while w != P.final_vertex:
        path.append((P.parent[w], w))
        w = P.parent[w]
    keys = {tuple(e): i for i, e in enumerate(mesh.edges)}
    u = np.zeros(mesh.num_edges)
    expected = 0.0
    rng = np.random.default_rng(2)
    for a, b in path:
        i = keys[(min(a, b), max(a, b))]
        u[i] = rng.standard_normal()
        expected += u[i] * (1.0 if a < b else -1.0)
    assert np.isclose(P.apply(1, u)[v], expected)


def test_potential_vs_bstar(op):
    mesh, P = op
    rng = np.random.default_rng(3)
    d = mesh.incidence()
    u = d[1] @ rng.standard_normal(mesh.num_edges)
    p, h = P.apply(2, u), BStarOperator(mesh, 2)(u)
    assert np.allclose(d[1] @ p, u, atol=1e-10)
    M = mass_matrix(mesh, 1)
    assert h @ M @ h <= p @ M @ p + 1e-12


def test_unstructured_mesh_is_rejected():
    with pytest.raises(RuntimeError, match="not strongly collapsible"):
        StrongCollapsePoincare3D(gmsh_box_mesh(0.3))
