"""
TEAM workshop problem 7 (asymmetrical conductor with a hole): geometry and coil source.

Geometry (metres), following the TEAM 7 description as implemented in NGSolve's
TEAM-problems collection:

* aluminium plate [0, 0.294]^2 x [0, 0.019] with the hole [0.018, 0.126]^2;
* coil: the region between the offsets by 25 mm and by 50 mm (rounded corners)
  of the square [0.144, 0.244] x [0.050, 0.150], for 0.049 <= z <= 0.149;
  the 2742 ampere-turns circulate counter-clockwise seen from +z;
* the coil window (inside the inner offset) is meshed as a separate air volume;
* air box [-0.2, 0.5]^3.

Source current.  With dist(x, y) the distance to the central square and
J0 = 2742 / (0.025 * 0.1) A/m^2, the field

    T = J0 * clamp(0.05 - dist, 0, 0.025) * e_z   for 0.049 <= z <= 0.149  (0 otherwise)

satisfies curl T = J (the coil current density) exactly.  T is continuous
across the lateral coil surfaces, and its jump across the planes z = 0.049,
0.149 is normal to them, so there is no surface current.  The discrete source
J_h = d T_h, with T_h the de Rham interpolant of T, is therefore exactly closed.
The measurement line A1-B1 is y = 0.072, z = 0.034, 0 <= x <= 0.288.
"""

import numpy as np

from .mesh3d import _gmsh_to_tetmesh

TURNS = 2742.0
J0 = TURNS / (0.025 * 0.100)
SQUARE = (0.144, 0.244, 0.050, 0.150)  # central square of the coil
Z0, Z1 = 0.049, 0.149
AIRBOX = ((-0.2, -0.2, -0.2), (0.5, 0.5, 0.5))
COIL_CENTER = np.array([0.194, 0.100, 0.099])


def _dist_to_square(x, y):
    px = np.clip(x, SQUARE[0], SQUARE[1])
    py = np.clip(y, SQUARE[2], SQUARE[3])
    return np.hypot(x - px, y - py), px, py


def current_potential(pts):
    """T(x) (vector field, shape (n, 3)) with curl T = coil current density."""
    pts = np.asarray(pts, float)
    d, _, _ = _dist_to_square(pts[:, 0], pts[:, 1])
    inz = (pts[:, 2] >= Z0) & (pts[:, 2] <= Z1)
    T = np.zeros_like(pts)
    T[:, 2] = J0 * np.clip(0.05 - d, 0.0, 0.025) * inz
    return T


def current_density(pts):
    """The coil current density J (counter-clockwise, magnitude J0 in the winding)."""
    pts = np.asarray(pts, float)
    d, px, py = _dist_to_square(pts[:, 0], pts[:, 1])
    inside = (d >= 0.025) & (d <= 0.05) & (pts[:, 2] >= Z0) & (pts[:, 2] <= Z1)
    J = np.zeros_like(pts)
    with np.errstate(invalid="ignore", divide="ignore"):
        J[:, 0] = np.where(inside, (py - pts[:, 1]) / d, 0.0)
        J[:, 1] = np.where(inside, (pts[:, 0] - px) / d, 0.0)
    return J0 * J


def coil_quadrature(n_len=40, n_w=4, n_h=8):
    """Quadrature points and weights (volumes) on the coil winding, Gauss in each direction."""
    gw, ww = np.polynomial.legendre.leggauss(n_w)
    gh, wh = np.polynomial.legendre.leggauss(n_h)
    gl, wl = np.polynomial.legendre.leggauss(n_len)
    r = 0.0375 + 0.0125 * gw          # distance to the square, in [0.025, 0.05]
    wr = 0.0125 * ww
    z = 0.5 * (Z0 + Z1) + 0.05 * gh
    wz = 0.05 * wh
    x0, x1, y0, y1 = SQUARE
    pts, wts = [], []
    # four straight parts: offset the square edges outward
    for (ax, ay, bx, by, nx, ny) in [(x0, y0, x1, y0, 0, -1), (x1, y0, x1, y1, 1, 0),
                                     (x1, y1, x0, y1, 0, 1), (x0, y1, x0, y0, -1, 0)]:
        L = np.hypot(bx - ax, by - ay)
        s = 0.5 * (1 + gl)
        ws = 0.5 * wl * L
        S, R, Z = np.meshgrid(s, r, z, indexing="ij")
        W = ws[:, None, None] * wr[None, :, None] * wz[None, None, :]
        X = ax + S * (bx - ax) + R * nx
        Y = ay + S * (by - ay) + R * ny
        pts.append(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1))
        wts.append(W.ravel())
    # four quarter annuli at the corners (polar coordinates, Jacobian r)
    for (cx, cy, th0) in [(x1, y0, -np.pi / 2), (x1, y1, 0.0), (x0, y1, np.pi / 2),
                          (x0, y0, np.pi)]:
        th = th0 + np.pi / 4 * (1 + gl)
        wth = np.pi / 4 * wl
        TH, R, Z = np.meshgrid(th, r, z, indexing="ij")
        W = wth[:, None, None] * (wr[None, :, None] * R[0:1, :, 0:1]) * wz[None, None, :]
        X = cx + R * np.cos(TH)
        Y = cy + R * np.sin(TH)
        pts.append(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1))
        wts.append(np.broadcast_to(W, TH.shape).ravel())
    return np.concatenate(pts), np.concatenate(wts)


def biot_savart(points, quad=None, chunk=64):
    """Free-space field H(x) = (1/4 pi) int J(y) x (x - y) / |x - y|^3 dy of the coil (A/m)."""
    if quad is None:
        quad = coil_quadrature()
    qp, qw = quad
    Jq = current_density(qp)
    # points on the winding boundary may be classified outside: use the exact direction field
    d, px, py = _dist_to_square(qp[:, 0], qp[:, 1])
    Jq = J0 * np.stack([(py - qp[:, 1]) / d, (qp[:, 0] - px) / d, np.zeros(len(qp))], 1)
    Jw = Jq * qw[:, None]
    points = np.asarray(points, float)
    H = np.zeros_like(points)
    for s in range(0, len(points), chunk):
        R = points[s:s + chunk, None, :] - qp[None, :, :]
        r3 = np.linalg.norm(R, axis=2) ** 3
        H[s:s + chunk] = np.einsum("pqc,pq->pc", np.cross(Jw[None, :, :], R), 1.0 / r3) / (4 * np.pi)
    return H


def team7_mesh(h_fine=0.012, h_coarse=0.06, refine_box=((-0.02, -0.02, -0.02), (0.316, 0.316, 0.17)),
               algorithm=1, optimize=True):
    """Tetrahedral mesh of the TEAM 7 air box conforming to the plate, coil and coil window.

    Returns (mesh, regions) with boolean masks over tetrahedra for "plate", "coil", "window", "air".
    """
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("team7")
        occ = gmsh.model.occ
        lo, hi = np.array(AIRBOX[0]), np.array(AIRBOX[1])
        air = occ.addBox(*lo, *(hi - lo))
        plate = occ.addBox(0, 0, 0, 0.294, 0.294, 0.019)
        hole = occ.addBox(0.018, 0.018, 0, 0.108, 0.108, 0.019)
        plate_cut, _ = occ.cut([(3, plate)], [(3, hole)])
        x0, x1, y0, y1 = SQUARE
        outer = occ.addRectangle(x0 - 0.05, y0 - 0.05, Z0, x1 - x0 + 0.1, y1 - y0 + 0.1,
                                 roundedRadius=0.05)
        inner = occ.addRectangle(x0 - 0.025, y0 - 0.025, Z0, x1 - x0 + 0.05, y1 - y0 + 0.05,
                                 roundedRadius=0.025)
        ext_o = occ.extrude([(2, outer)], 0, 0, Z1 - Z0)
        ext_i = occ.extrude([(2, inner)], 0, 0, Z1 - Z0)
        vol_o = [e for e in ext_o if e[0] == 3]
        vol_i = [e for e in ext_i if e[0] == 3]
        coil, _ = occ.cut(vol_o, vol_i, removeTool=False)
        occ.fragment([(3, air)], plate_cut + coil + vol_i)
        occ.synchronize()
        # identify the volumes by their centres of mass
        groups = {"plate": [], "coil": [], "window": [], "air": []}
        for dim, tag in gmsh.model.getEntities(3):
            c = np.array(occ.getCenterOfMass(dim, tag))
            if c[2] < 0.019 + 1e-9 and np.all(c[:2] > -1e-9) and np.all(c[:2] < 0.294) \
                    and occ.getMass(dim, tag) < 0.294 ** 2 * 0.019 + 1e-12:
                groups["plate"].append(tag)
            elif Z0 - 1e-9 < c[2] < Z1 + 1e-9 and occ.getMass(dim, tag) < 0.25 * 0.25 * 0.1:
                # coil and window share their centre of mass; the coil reaches further out
                xmin = gmsh.model.getBoundingBox(dim, tag)[0]
                groups["coil" if xmin < SQUARE[0] - 0.0375 else "window"].append(tag)
            else:
                groups["air"].append(tag)
        phys = {}
        for i, (name, tags) in enumerate(groups.items()):
            if not tags:
                raise RuntimeError(f"TEAM 7 geometry: no volume found for {name}")
            phys[name] = gmsh.model.addPhysicalGroup(3, tags, i + 1)
        # mesh size: fine near plate and coil, coarse elsewhere
        f = gmsh.model.mesh.field.add("Box")
        (bx0, by0, bz0), (bx1, by1, bz1) = refine_box
        for key, val in [("VIn", h_fine), ("VOut", h_coarse), ("XMin", bx0), ("XMax", bx1),
                         ("YMin", by0), ("YMax", by1), ("ZMin", bz0), ("ZMax", bz1),
                         ("Thickness", 0.1)]:
            gmsh.model.mesh.field.setNumber(f, key, val)
        gmsh.model.mesh.field.setAsBackgroundMesh(f)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm)
        if optimize:
            gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)
        return _gmsh_to_tetmesh(gmsh, physical=phys)
    finally:
        gmsh.finalize()


def locate(mesh, pts, chunk=4096):
    """Containing tetrahedra and barycentric coordinates of points (-1 if outside the mesh)."""
    from .whitney3d import barycentric_gradients
    pts = np.asarray(pts, float)
    G = barycentric_gradients(mesh)
    X0 = mesh.vertices[mesh.tets[:, 0]]
    E = (np.arange(4) == 0)[None, :] - np.einsum("tic,tc->ti", G, X0)
    lo = mesh.vertices[mesh.tets].min(axis=1) - 1e-12
    hi = mesh.vertices[mesh.tets].max(axis=1) + 1e-12
    tets = -np.ones(len(pts), dtype=np.int64)
    bary = np.zeros((len(pts), 4))
    for i, p in enumerate(pts):
        cand = np.flatnonzero(np.all((lo <= p) & (hi >= p), axis=1))
        if len(cand) == 0:
            continue
        lam = np.einsum("tic,c->ti", G[cand], p) + E[cand]
        j = np.argmax(lam.min(axis=1))
        if lam[j].min() >= -1e-9:
            tets[i] = cand[j]
            bary[i] = lam[j]
    return tets, bary
