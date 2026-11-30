import numpy as np

from discrete_poincare import team7 as T7
from discrete_poincare import whitney3d as W


def test_coil_quadrature_volume():
    _, w = T7.coil_quadrature()
    exact = ((0.04 - (4 - np.pi) * 0.05 ** 2) - (0.0225 - (4 - np.pi) * 0.025 ** 2)) * 0.1
    assert np.isclose(w.sum(), exact, rtol=1e-12)


def test_amperes_law_for_biot_savart():
    # rectangular loop in the plane y = 0.1 around the right side of the coil
    # (x in [0.269, 0.294], z in [0.049, 0.149]); it links all 2742 turns once
    g, wg = np.polynomial.legendre.leggauss(40)
    corners = np.array([[0.20, 0.1, 0.02], [0.35, 0.1, 0.02], [0.35, 0.1, 0.18], [0.20, 0.1, 0.18]])
    circ = 0.0
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        pts = a + 0.5 * (1 + g)[:, None] * (b - a)
        H = T7.biot_savart(pts)
        circ += 0.5 * np.sum(wg * (H @ (b - a)))
    assert np.isclose(abs(circ), T7.TURNS, rtol=1e-3)


def test_source_is_closed_and_consistent():
    mesh, reg = T7.team7_mesh(h_fine=0.03, h_coarse=0.12)
    assert mesh.euler_characteristic() == 1
    assert np.isclose(mesh.volumes[reg["plate"]].sum(), (0.294 ** 2 - 0.108 ** 2) * 0.019)
    Th = W.de_rham(mesh, 1, T7.current_potential, degree=6)
    d0, d1, d2 = mesh.incidence()
    J = d1 @ Th
    assert np.abs(d2 @ J).max() < 1e-12 * np.abs(J).max()
    R2J = W.de_rham(mesh, 2, T7.current_density, degree=6)
    assert np.linalg.norm(J - R2J) / np.linalg.norm(R2J) < 0.05
    # T_h vanishes in the plate; J_h vanishes away from the coil (near the curved coil
    # surfaces a few faces outside the meshed coil carry current: the analytic winding
    # is approximated by a polyhedron)
    assert np.abs(Th[np.unique(mesh.tet_edges[reg["plate"]])]).max() == 0.0
    c = mesh.barycenters(2)
    d, _, _ = T7._dist_to_square(c[:, 0], c[:, 1])
    near = (d > 0.025 - 0.03) & (d < 0.05 + 0.03) & (c[:, 2] > T7.Z0 - 0.03) & (c[:, 2] < T7.Z1 + 0.03)
    assert np.abs(J[~near]).max() < 1e-9 * np.abs(J).max()
