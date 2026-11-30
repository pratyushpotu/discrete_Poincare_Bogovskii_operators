import numpy as np
import pytest

from discrete_poincare.mesh3d import (LOCAL_EDGES, LOCAL_FACES, kuhn_cube_mesh,
                                      gmsh_box_mesh, gmsh_cut_box_mesh)
from discrete_poincare import whitney3d as W


def _meshes():
    out = [kuhn_cube_mesh(3), kuhn_cube_mesh(4, perturb=0.15, seed=1)]
    try:
        out.append(gmsh_box_mesh(0.35))
    except ImportError:  # gmsh not installed
        pass
    return out


MESHES = _meshes()


@pytest.mark.parametrize("mesh", MESHES)
def test_complex_and_topology(mesh):
    d0, d1, d2 = mesh.incidence()
    assert abs(d1 @ d0).max() == 0
    assert abs(d2 @ d1).max() == 0
    assert mesh.euler_characteristic() == 1
    assert np.isclose(mesh.volumes.sum(), 1.0)
    # boundary is a 2-sphere
    bf = mesh.faces[mesh.boundary_faces]
    nb_e = mesh.boundary_edges.sum()
    assert mesh.boundary_vertices.sum() - nb_e + len(bf) == 2
    # relative complex: restricted coboundaries still form a complex
    assert abs(mesh.d(1, True) @ mesh.d(0, True)).max() == 0
    assert abs(mesh.d(2, True) @ mesh.d(1, True)).max() == 0


def test_non_contractible_domains():
    # slot cut half-way through: contractible but not star-shaped
    m = gmsh_cut_box_mesh(0.25, holes=[((0.3, -0.1, 0.4), (0.7, 0.7, 0.6))])
    assert m.euler_characteristic() == 1
    # through-hole: a solid torus, chi = 0
    m = gmsh_cut_box_mesh(0.25, holes=[((0.35, 0.35, -0.1), (0.65, 0.65, 1.1))])
    assert m.euler_characteristic() == 0


@pytest.mark.parametrize("k", [1, 2])
def test_basis_duality(k):
    mesh = MESHES[1]
    n = 7
    if k == 1:
        s, w = W.line_quadrature(4)
        for i, (a, b) in enumerate(LOCAL_EDGES):
            bary = np.zeros((len(s), 4))
            bary[:, a], bary[:, b] = 1 - s, s
            phi = W.whitney_basis(mesh, 1, bary)[:n]  # (n, nq, 6, 3)
            p = mesh.vertices[mesh.tets[:n]]
            t = p[:, b] - p[:, a]
            vals = np.einsum("q,tqjc,tc->tj", w, phi, t)
            assert np.allclose(vals, np.eye(6)[i][None, :])
    else:
        bq, w = W.triangle_quadrature(4)
        for i, f in enumerate(LOCAL_FACES):
            bary = np.zeros((len(w), 4))
            bary[:, f] = bq
            phi = W.whitney_basis(mesh, 2, bary)[:n]
            p = mesh.vertices[mesh.tets[:n]]
            nrm = np.cross(p[:, f[1]] - p[:, f[0]], p[:, f[2]] - p[:, f[0]])
            vals = 0.5 * np.einsum("q,tqjc,tc->tj", w, phi, nrm)
            assert np.allclose(vals, np.eye(4)[i][None, :])


@pytest.mark.parametrize("mesh", MESHES)
def test_commuting_de_rham(mesh):
    f0 = lambda x: x[:, 0] * x[:, 1] ** 2 + x[:, 2] ** 3
    g0 = lambda x: np.stack([x[:, 1] ** 2, 2 * x[:, 0] * x[:, 1], 3 * x[:, 2] ** 2], 1)
    F1 = lambda x: np.stack([x[:, 1] * x[:, 2] ** 2, x[:, 0] ** 2 * x[:, 2], x[:, 0] * x[:, 1] ** 2], 1)
    C1 = lambda x: np.stack([2 * x[:, 0] * x[:, 1] - x[:, 0] ** 2,
                             2 * x[:, 1] * x[:, 2] - x[:, 1] ** 2,
                             2 * x[:, 0] * x[:, 2] - x[:, 2] ** 2], 1)
    F2 = lambda x: np.stack([x[:, 0] ** 2 * x[:, 1], x[:, 1] ** 2 * x[:, 2], x[:, 2] ** 2 * x[:, 0]], 1)
    D2 = lambda x: 2 * (x[:, 0] * x[:, 1] + x[:, 1] * x[:, 2] + x[:, 2] * x[:, 0])
    d0, d1, d2 = mesh.incidence()
    assert np.allclose(d0 @ W.de_rham(mesh, 0, f0), W.de_rham(mesh, 1, g0))
    assert np.allclose(d1 @ W.de_rham(mesh, 1, F1), W.de_rham(mesh, 2, C1))
    assert np.allclose(d2 @ W.de_rham(mesh, 2, F2), W.de_rham(mesh, 3, D2))


@pytest.mark.parametrize("mesh", MESHES)
def test_reproduces_constants_and_d_basis(mesh):
    rng = np.random.default_rng(0)
    npt = 50
    tets = rng.integers(0, mesh.num_tets, npt)
    bary = rng.dirichlet(np.ones(4), npt)
    a = np.array([0.3, -1.2, 0.7])
    const_v = lambda x: np.tile(a, (len(x), 1))
    for k in (1, 2):
        c = W.de_rham(mesh, k, const_v)
        assert np.allclose(W.evaluate(mesh, k, c, tets, bary), a[None, :])
    c = W.de_rham(mesh, 3, lambda x: 2.5 * np.ones(len(x)))
    assert np.allclose(W.evaluate(mesh, 3, c, tets, bary), 2.5)
    # d of the Whitney basis agrees with the incidence matrices
    d = mesh.incidence()
    for k in (0, 1, 2):
        c = rng.standard_normal(mesh.num_simplices(k))
        db = W.whitney_d_basis(mesh, k)[tets]  # (npt, nl, ncomp)
        idx = mesh.local_to_global(k)[tets]
        lhs = np.einsum("ni,nic->nc", c[idx], db)
        rhs = W.evaluate(mesh, k + 1, d[k] @ c, tets, bary)
        assert np.allclose(lhs.squeeze(), rhs.squeeze())


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_mass_matrices(k):
    mesh = MESHES[-1]
    M = W.mass_matrix(mesh, k)
    assert abs(M - M.T).max() < 1e-12
    rng = np.random.default_rng(k)
    c = rng.standard_normal(mesh.num_simplices(k))
    zero = (lambda x: np.zeros(len(x))) if k in (0, 3) else (lambda x: np.zeros((len(x), 3)))
    assert np.isclose(c @ (M @ c), W.l2_error(mesh, k, c, zero, degree=2) ** 2)
    # chunked assembly gives the same matrix
    assert abs(W.mass_matrix(mesh, k, chunk=17) - M).max() < 1e-12
    # SPD
    ev = np.linalg.eigvalsh(M.toarray())
    assert ev.min() > 0


def test_interpolation_converges():
    F = lambda x: np.stack([np.sin(x[:, 1]), np.cos(x[:, 2]) * x[:, 0], np.exp(x[:, 0])], 1)
    errs = []
    for n in (2, 4, 8):
        m = kuhn_cube_mesh(n, perturb=0.1, seed=n)
        errs.append(W.l2_error(m, 1, W.de_rham(m, 1, F), F))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rates > 0.85)
