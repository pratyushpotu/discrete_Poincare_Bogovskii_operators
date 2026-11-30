import numpy as np
import scipy.linalg as sla
import pytest

from discrete_poincare.mesh3d import kuhn_cube_mesh
from discrete_poincare.whitney3d import mass_matrix
from discrete_poincare.baselines3d import BStarOperator
from discrete_poincare.collapse3d import CollapsePoincare3D
from discrete_poincare.norms3d import operator_norm, matrix_operator

MESH = kuhn_cube_mesh(2, perturb=0.1, seed=5)


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_bstar_transpose(k, boundary):
    H = BStarOperator(MESH, k, boundary=boundary)
    rng = np.random.default_rng(k)
    u = rng.standard_normal(MESH.num_simplices(k))
    z = rng.standard_normal(MESH.num_simplices(k - 1))
    if boundary:
        bnd = (MESH.boundary_vertices, MESH.boundary_edges, MESH.boundary_faces)
        if k < 3:
            u[bnd[k]] = 0.0
        else:
            u -= u.sum() * MESH.volumes / MESH.volumes.sum()
        z[bnd[k - 1]] = 0.0
    assert np.isclose(H(u) @ z, u @ H.transpose(z))


def _dense(op_apply, n_in):
    return np.column_stack([op_apply(e) for e in np.eye(n_in)])


@pytest.mark.parametrize("k", [1, 2, 3])
def test_norms_against_dense(k):
    P = CollapsePoincare3D(MESH)
    Pk = P.matrix(k).toarray()
    Mi, Mo = mass_matrix(MESH, k).toarray(), mass_matrix(MESH, k - 1).toarray()
    # full space
    lam = sla.eigh(Pk.T @ Mo @ Pk, Mi, eigvals_only=True)[-1]
    got = operator_norm(MESH, k, *matrix_operator(P.matrix(k)), exact=False, tol=1e-10)
    assert np.isclose(got, np.sqrt(lam), rtol=1e-6)
    # exact forms: Pi = d H (dense)
    H = BStarOperator(MESH, k)
    d = MESH.incidence()[k - 1]
    Pi = d @ _dense(H, MESH.num_simplices(k))
    lam = sla.eigh(Pi.T @ Pk.T @ Mo @ Pk @ Pi, Mi, eigvals_only=True)[-1]
    got = operator_norm(MESH, k, *matrix_operator(P.matrix(k)), exact=True, tol=1e-10)
    assert np.isclose(got, np.sqrt(lam), rtol=1e-6)


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_bstar_norm_is_poincare_constant(k, boundary):
    # ||H||_exact = 1 / sqrt(smallest positive eigenvalue of (d^T M_k d, M_{k-1})), on the
    # spaces with vanishing traces (mean zero for k = 3) if boundary
    d = MESH.d(k - 1, boundary=boundary).toarray()
    Mk = mass_matrix(MESH, k, boundary=boundary).toarray()
    Mk1 = mass_matrix(MESH, k - 1, boundary=boundary).toarray()
    ev = sla.eigh(d.T @ Mk @ d, Mk1, eigvals_only=True)
    lam_min = ev[ev > 1e-9 * ev.max()].min()
    H = BStarOperator(MESH, k, boundary=boundary)
    for seed in range(3):  # the result must not depend on the start vector of the Lanczos method
        got = operator_norm(MESH, k, H, H.transpose, exact=True, boundary=boundary, bstar=H,
                            tol=1e-10, seed=seed)
        assert np.isclose(got, 1 / np.sqrt(lam_min), rtol=1e-6)
