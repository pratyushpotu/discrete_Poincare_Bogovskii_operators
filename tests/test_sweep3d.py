"""Tests for the Whitney form based operator of a Lipschitz contraction (sweep, then cone)."""

import warnings

import numpy as np
import pytest

from discrete_poincare.geometric3d import SweepPoincare3D, generic_point
from discrete_poincare.mesh3d import gmsh_cut_box_mesh, kuhn_cube_mesh, kuhn_voxel_mesh
from discrete_poincare import whitney3d as W

SLOT = [((0.3, -0.1, 0.45), (1.1, 0.9, 0.55))]
SLOT_CENTER = np.array([0.15, 0.5, 0.5])


def slot_mask(n):
    m = np.ones((n, n, n), dtype=bool)
    m[int(round(0.3 * n)):, : int(round(0.9 * n)), int(np.floor(0.45 * n)): int(np.ceil(0.55 * n))] = False
    return m


def _meshes():
    return [
        ("Kuhn cube", kuhn_cube_mesh(3), np.array([0.5, 0.5, 0.5])),
        ("Kuhn slot", kuhn_voxel_mesh(slot_mask(6), h=1.0 / 6), SLOT_CENTER),
        ("gmsh slot", gmsh_cut_box_mesh(0.25, holes=SLOT), SLOT_CENTER),
    ]


@pytest.fixture(scope="module")
def operators():
    out = []
    for name, mesh, center in _meshes():
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # every simplex must lie in the mesh
            op = SweepPoincare3D(mesh, generic_point(mesh, center), axis=0, threads=2)
            for k in (1, 2, 3):
                op.apply(k, np.zeros(mesh.num_simplices(k)))
        out.append((name, mesh, op))
    return out


def test_homotopy_identities(operators):
    rng = np.random.default_rng(0)
    for name, mesh, op in operators:
        d = mesh.incidence()
        w = [rng.standard_normal(mesh.num_simplices(k)) for k in range(4)]
        r0 = op.apply(1, d[0] @ w[0]) - (w[0] - op.evaluate_0form_at_a(w[0]))
        assert np.abs(r0).max() < 1e-11 * np.abs(w[0]).max(), name
        for k in (1, 2):
            r = d[k - 1] @ op.apply(k, w[k]) + op.apply(k + 1, d[k] @ w[k]) - w[k]
            assert np.abs(r).max() < 1e-11 * np.abs(w[k]).max(), (name, k)
        r3 = d[2] @ op.apply(3, w[3]) - w[3]
        assert np.abs(r3).max() < 1e-11 * np.abs(w[3]).max(), name


def test_full_coverage(operators):
    for name, mesh, op in operators:
        for k in (1, 2, 3):
            op.apply(k, np.zeros(mesh.num_simplices(k)))
            assert np.all(np.abs(op.coverage - 1.0) < 1e-8), (name, k)


def _area(p, q, r):
    return 0.5 * np.cross(q - p, r - p)


def _vol(p, q, r, s):
    return np.einsum("ij,ij->i", q - p, np.cross(r - p, s - p)) / 6.0


def test_constant_forms_match_the_flat_chain(operators):
    """Whitney forms reproduce constants, so P u is the flat-chain formula exactly."""
    U = np.array([0.3, -1.2, 0.7])
    f = 1.7
    for name, mesh, op in operators:
        a = op.a
        X = mesh.vertices

        def pi(P):
            P = P.copy()
            P[:, 0] = a[0]
            return P

        u1 = W.de_rham(mesh, 1, lambda x: np.broadcast_to(U, x.shape))
        assert np.allclose(op.apply(1, u1), (X - a) @ U, atol=1e-12)
        e0, e1 = X[mesh.edges[:, 0]], X[mesh.edges[:, 1]]
        A = (_area(np.broadcast_to(a, e0.shape), pi(e0), pi(e1)) + _area(pi(e0), e0, e1)
             - _area(pi(e0), pi(e1), e1))
        u2 = W.de_rham(mesh, 2, lambda x: np.broadcast_to(U, x.shape))
        assert np.allclose(op.apply(2, u2), A @ U, atol=1e-12), name
        F = [X[mesh.faces[:, i]] for i in range(3)]
        V = (_vol(pi(F[0]), F[0], F[1], F[2]) - _vol(pi(F[0]), pi(F[1]), F[1], F[2])
             + _vol(pi(F[0]), pi(F[1]), pi(F[2]), F[2]))
        u3 = W.de_rham(mesh, 3, lambda x: np.full(len(x), f))
        assert np.allclose(op.apply(3, u3), f * V, atol=1e-12), name


def test_walk_finds_all_pieces():
    for mesh, center in [(kuhn_voxel_mesh(slot_mask(4), h=0.25), SLOT_CENTER),
                         (gmsh_cut_box_mesh(0.3, holes=SLOT), SLOT_CENTER)]:
        a = generic_point(mesh, center)
        op = SweepPoincare3D(mesh, a, threads=1)
        ref = SweepPoincare3D(mesh, a, threads=1, seed_all=True)
        for k in (1, 2, 3):
            D = op.matrix(k) - ref.matrix(k)
            assert (abs(D).max() if D.nnz else 0.0) < 1e-13, k


def test_matrix_matches_apply(operators):
    rng = np.random.default_rng(1)
    for name, mesh, op in operators:
        for k in (1, 2, 3):
            u = rng.standard_normal(mesh.num_simplices(k))
            v = op.apply(k, u)
            assert np.abs(op.matrix(k) @ u - v).max() < 1e-12 * max(1.0, np.abs(v).max()), (name, k)


def test_warns_when_the_contraction_leaves_the_mesh():
    mesh = kuhn_voxel_mesh(slot_mask(6), h=1.0 / 6)
    op = SweepPoincare3D(mesh, generic_point(mesh, [0.6, 0.95, 0.5]), axis=0, threads=1)
    with pytest.warns(UserWarning, match="not covered"):
        op.apply(2, np.zeros(mesh.num_faces))
