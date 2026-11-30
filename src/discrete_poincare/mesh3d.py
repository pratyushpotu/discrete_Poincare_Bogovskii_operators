"""
Tetrahedral meshes in 3D: topology, orientations, incidence matrices and
mesh generators.

Orientation conventions (shared by every 3D module)
---------------------------------------------------
* Vertices, edges and faces are oriented by increasing global vertex index,
  i.e. edge ``[a, b]`` with ``a < b`` and face ``[a, b, c]`` with
  ``a < b < c``.  The face normal is ``(x_b - x_a) x (x_c - x_a)``.
* Tetrahedra are oriented positively (agreeing with R^3).  The value of a
  3-cochain on a tetrahedron is therefore the integral of a density over it.
* ``tets`` are stored with sorted vertex indices.  ``tet_sign[t]`` is +1 if the
  sorted order is positively oriented and -1 otherwise.

With these conventions the local sub-simplices of a sorted tetrahedron are
globally sorted, so the local Whitney bases need no sign corrections, except
for the factor ``tet_sign`` in the boundary of a tetrahedron.
"""

import numpy as np
import scipy.sparse as sp

# Local sub-simplices of a sorted tetrahedron [0, 1, 2, 3].
LOCAL_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64)
# Face i is opposite vertex i; it appears in the boundary with sign (-1)^i.
LOCAL_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int64)
# Edges [a,b], [a,c], [b,c] of a sorted face [a,b,c]; boundary signs +1, -1, +1.
FACE_LOCAL_EDGES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
FACE_EDGE_SIGNS = np.array([1.0, -1.0, 1.0])


def _unique_rows(a):
    """Unique rows of an integer array in lexicographic order, with inverse map."""
    a = np.asarray(a, dtype=np.int64)
    order = np.lexsort(a.T[::-1])
    s = a[order]
    new = np.ones(len(s), dtype=bool)
    new[1:] = np.any(s[1:] != s[:-1], axis=1)
    uniq = s[new]
    inv = np.empty(len(a), dtype=np.int64)
    inv[order] = np.cumsum(new) - 1
    return uniq, inv


class TetMesh:
    """A conforming tetrahedral mesh with the topology used by the 3D operators.

    Attributes
    ----------
    vertices : (nv, 3) float array
    tets : (nt, 4) int array, sorted vertex indices
    tet_sign : (nt,) int array, orientation of the sorted vertex order
    volumes : (nt,) float array
    edges : (ne, 2) int array, sorted
    faces : (nf, 3) int array, sorted
    tet_edges : (nt, 6) indices of the local edges ``LOCAL_EDGES``
    tet_faces : (nt, 4) indices of the local faces ``LOCAL_FACES``
    face_edges : (nf, 3) indices of the edges [a,b], [a,c], [b,c]
    face_tets : (nf, 2) the (one or two) tetrahedra containing a face, -1 if none
    boundary_vertices, boundary_edges, boundary_faces : boolean masks
    """

    def __init__(self, vertices, tets, check=True):
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        tets = np.sort(np.asarray(tets, dtype=np.int64), axis=1)
        p = self.vertices[tets]
        jac = p[:, 1:, :] - p[:, :1, :]
        det = np.linalg.det(jac)
        if check:
            scale = np.max(np.abs(jac).reshape(len(tets), -1), axis=1) ** 3
            bad = np.abs(det) <= 1e-12 * scale
            if np.any(bad):
                raise ValueError(f"{bad.sum()} degenerate tetrahedra in mesh")
        self.tets = tets
        self.tet_sign = np.where(det > 0, 1, -1).astype(np.int64)
        self.volumes = np.abs(det) / 6.0
        nv = len(self.vertices)

        # Edges and faces.
        self.edges, inv_e = _unique_rows(tets[:, LOCAL_EDGES].reshape(-1, 2))
        self.tet_edges = inv_e.reshape(-1, 6)
        self.faces, inv_f = _unique_rows(tets[:, LOCAL_FACES].reshape(-1, 3))
        self.tet_faces = inv_f.reshape(-1, 4)

        edge_keys = self.edges[:, 0] * nv + self.edges[:, 1]
        fe = self.faces[:, FACE_LOCAL_EDGES]  # (nf, 3, 2)
        self.face_edges = np.searchsorted(edge_keys, fe[..., 0] * nv + fe[..., 1])

        # Face -> tetrahedra adjacency.
        nf = len(self.faces)
        flat_f = self.tet_faces.ravel()
        flat_t = np.repeat(np.arange(len(tets)), 4)
        order = np.argsort(flat_f, kind="stable")
        counts = np.bincount(flat_f, minlength=nf)
        if np.any(counts > 2):
            raise ValueError("non-manifold mesh: a face is shared by more than two tetrahedra")
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.face_tets = -np.ones((nf, 2), dtype=np.int64)
        self.face_tets[:, 0] = flat_t[order[start]]
        two = counts == 2
        self.face_tets[two, 1] = flat_t[order[start[two] + 1]]

        # Boundary.
        self.boundary_faces = counts == 1
        self.boundary_edges = np.zeros(len(self.edges), dtype=bool)
        self.boundary_edges[self.face_edges[self.boundary_faces].ravel()] = True
        self.boundary_vertices = np.zeros(nv, dtype=bool)
        self.boundary_vertices[self.faces[self.boundary_faces].ravel()] = True

        self._incidence = None

    # ------------------------------------------------------------------ sizes
    @property
    def num_vertices(self):
        return len(self.vertices)

    @property
    def num_edges(self):
        return len(self.edges)

    @property
    def num_faces(self):
        return len(self.faces)

    @property
    def num_tets(self):
        return len(self.tets)

    def num_simplices(self, k):
        return (self.num_vertices, self.num_edges, self.num_faces, self.num_tets)[k]

    def simplices(self, k):
        if k == 0:
            return np.arange(self.num_vertices)[:, None]
        return (None, self.edges, self.faces, self.tets)[k]

    def euler_characteristic(self):
        return self.num_vertices - self.num_edges + self.num_faces - self.num_tets

    def mesh_size(self):
        """Maximal edge length."""
        e = self.vertices[self.edges[:, 1]] - self.vertices[self.edges[:, 0]]
        return float(np.sqrt((e * e).sum(axis=1)).max())

    def local_to_global(self, k):
        """(nt, n_local) array of global indices of the local k-simplices."""
        return (self.tets, self.tet_edges, self.tet_faces, np.arange(self.num_tets)[:, None])[k]

    def interior(self, k):
        """Indices of the interior k-simplices (all tetrahedra for k = 3)."""
        if k == 3:
            return np.arange(self.num_tets)
        mask = (self.boundary_vertices, self.boundary_edges, self.boundary_faces)[k]
        return np.flatnonzero(~mask)

    # -------------------------------------------------------------- incidence
    def incidence(self):
        """Coboundary matrices [d0, d1, d2] (CSR) for the orientations above."""
        if self._incidence is None:
            ne, nf, nt, nv = self.num_edges, self.num_faces, self.num_tets, self.num_vertices
            r = np.repeat(np.arange(ne), 2)
            d0 = sp.csr_matrix((np.tile([-1.0, 1.0], ne), (r, self.edges.ravel())), shape=(ne, nv))
            r = np.repeat(np.arange(nf), 3)
            d1 = sp.csr_matrix((np.tile(FACE_EDGE_SIGNS, nf), (r, self.face_edges.ravel())),
                               shape=(nf, ne))
            r = np.repeat(np.arange(nt), 4)
            vals = (self.tet_sign[:, None] * np.array([1.0, -1.0, 1.0, -1.0])[None, :]).ravel()
            d2 = sp.csr_matrix((vals, (r, self.tet_faces.ravel())), shape=(nt, nf))
            self._incidence = [d0, d1, d2]
        return self._incidence

    def d(self, k, boundary=False):
        """Coboundary C^k -> C^{k+1}; restricted to interior simplices if ``boundary``."""
        dk = self.incidence()[k]
        if not boundary:
            return dk
        return dk[self.interior(k + 1)][:, self.interior(k)].tocsr()

    # -------------------------------------------------------------- utilities
    def vertex_tets(self):
        """CSR-like adjacency (offsets, tet indices) from vertices to tetrahedra."""
        flat_v = self.tets.ravel()
        flat_t = np.repeat(np.arange(self.num_tets), 4)
        order = np.argsort(flat_v, kind="stable")
        counts = np.bincount(flat_v, minlength=self.num_vertices)
        offsets = np.concatenate([[0], np.cumsum(counts)])
        return offsets, flat_t[order]

    def barycenters(self, k):
        """Barycenters of the k-simplices."""
        if k == 0:
            return self.vertices.copy()
        return self.vertices[self.simplices(k)].mean(axis=1)

    def __repr__(self):
        return (f"TetMesh(nv={self.num_vertices}, ne={self.num_edges}, nf={self.num_faces}, "
                f"nt={self.num_tets}, h={self.mesh_size():.3g})")


# ======================================================================
# Mesh generators
# ======================================================================

def kuhn_cube_mesh(n, lower=(0.0, 0.0, 0.0), upper=(1.0, 1.0, 1.0), perturb=0.0, seed=0):
    """Kuhn (Freudenthal) triangulation of a box with n^3 cubes, 6 tets per cube.

    ``perturb`` moves interior vertices by up to ``perturb * h`` in each
    coordinate (uniformly at random), producing an unstructured-looking mesh;
    values up to about 0.15 keep all tetrahedra valid.
    """
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    t = np.linspace(0.0, 1.0, n + 1)
    X, Y, Z = np.meshgrid(t, t, t, indexing="ij")
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k
    I, J, K = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()
    tets = []
    unit = np.eye(3, dtype=np.int64)
    for perm in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        c = np.zeros((len(I), 3), dtype=np.int64)
        path = [idx(I, J, K)]
        for axis in perm:
            c = c + unit[axis]
            path.append(idx(I + c[:, 0], J + c[:, 1], K + c[:, 2]))
        tets.append(np.stack(path, axis=1))
    tets = np.concatenate(tets)
    if perturb > 0:
        rng = np.random.default_rng(seed)
        h = 1.0 / n
        interior = np.all((verts > 1e-12) & (verts < 1 - 1e-12), axis=1)
        verts[interior] += perturb * h * rng.uniform(-1, 1, size=(interior.sum(), 3))
    verts = lower + verts * (upper - lower)
    return TetMesh(verts, tets)


def kuhn_voxel_mesh(mask, h=1.0, lower=(0.0, 0.0, 0.0), perturb=0.0, seed=0):
    """Kuhn triangulation (6 tets per cube) of a union of grid cubes of size h.

    ``mask[i, j, k]`` selects the cube [i, i+1] x [j, j+1] x [k, k+1] (times h, shifted by
    ``lower``).  The same diagonal is used in every cube, so the triangulation is
    conforming.  ``perturb`` moves the vertices that are not on the boundary of the
    domain by up to ``perturb * h`` per coordinate.
    """
    mask = np.asarray(mask, dtype=bool)
    nx, ny, nz = mask.shape
    idx = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    I, J, K = np.nonzero(mask)
    unit = np.eye(3, dtype=np.int64)
    tets = []
    for perm in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        c = np.zeros((len(I), 3), dtype=np.int64)
        path = [idx(I, J, K)]
        for axis in perm:
            c = c + unit[axis]
            path.append(idx(I + c[:, 0], J + c[:, 1], K + c[:, 2]))
        tets.append(np.stack(path, axis=1))
    tets = np.concatenate(tets)
    gi, gj, gk = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    verts = np.asarray(lower, float) + h * np.stack([gi.ravel(), gj.ravel(), gk.ravel()], 1)
    used = np.unique(tets)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    mesh = TetMesh(verts[used], remap[tets])
    if perturb > 0:
        rng = np.random.default_rng(seed)
        v = mesh.vertices.copy()
        inner = ~mesh.boundary_vertices
        v[inner] += perturb * h * rng.uniform(-1, 1, size=(inner.sum(), 3))
        mesh = TetMesh(v, mesh.tets)
    return mesh


def _gmsh_to_tetmesh(gmsh, physical=None):
    """Read the current gmsh model's linear tetrahedra into a TetMesh.

    If ``physical`` is given (dict name -> physical volume tag), also returns
    a dict name -> boolean mask over tetrahedra.
    """
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)
    tag_to_idx = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    tag_to_idx[node_tags.astype(np.int64)] = np.arange(len(node_tags))
    types, elem_tags, elem_nodes = gmsh.model.mesh.getElements(dim=3)
    tets, tet_tags = [], []
    for ty, et, en in zip(types, elem_tags, elem_nodes):
        if ty != 4:
            raise ValueError("only linear tetrahedra (gmsh type 4) are supported")
        tets.append(tag_to_idx[en.astype(np.int64)].reshape(-1, 4))
        tet_tags.append(et.astype(np.int64))
    tets, tet_tags = np.concatenate(tets), np.concatenate(tet_tags)
    used = np.unique(tets)
    remap = np.full(len(coords), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    mesh = TetMesh(coords[used], remap[tets])
    if physical is None:
        return mesh
    # Tetrahedra were sorted row-wise only, so their order is unchanged.
    masks = {}
    pos = {int(t): i for i, t in enumerate(tet_tags)}
    for name, ptag in physical.items():
        m = np.zeros(len(tets), dtype=bool)
        for ent in gmsh.model.getEntitiesForPhysicalGroup(3, ptag):
            _, etags, _ = gmsh.model.mesh.getElements(3, ent)
            for et in etags:
                m[[pos[int(t)] for t in et]] = True
        masks[name] = m
    return mesh, masks


def gmsh_box_mesh(h, lower=(0.0, 0.0, 0.0), upper=(1.0, 1.0, 1.0), algorithm=1, seed=None,
                  optimize=True):
    """Unstructured Delaunay tetrahedral mesh of a box with target size h (requires gmsh)."""
    import gmsh
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("box")
        gmsh.model.occ.addBox(*lower, *(upper - lower))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm)
        if seed is not None:
            gmsh.option.setNumber("Mesh.RandomSeed", seed)
        if optimize:
            gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)
        return _gmsh_to_tetmesh(gmsh)
    finally:
        gmsh.finalize()


def gmsh_cut_box_mesh(h, outer=((0, 0, 0), (1, 1, 1)), holes=(), algorithm=1, optimize=True):
    """Box minus a union of boxes (e.g. a U- or slot-shaped, non-star-shaped domain).

    ``holes`` is a sequence of (lower, upper) corners of the boxes removed.
    The result must remain a 3-manifold with boundary.
    """
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cutbox")
        lo, up = np.asarray(outer[0], float), np.asarray(outer[1], float)
        b = gmsh.model.occ.addBox(*lo, *(up - lo))
        tools = []
        for hlo, hup in holes:
            hlo, hup = np.asarray(hlo, float), np.asarray(hup, float)
            tools.append((3, gmsh.model.occ.addBox(*hlo, *(hup - hlo))))
        if tools:
            gmsh.model.occ.cut([(3, b)], tools)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm)
        if optimize:
            gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)
        return _gmsh_to_tetmesh(gmsh)
    finally:
        gmsh.finalize()


def load_mesh(path):
    """Load linear tetrahedra from any file format meshio can read."""
    import meshio
    m = meshio.read(path)
    tets = np.concatenate([c.data for c in m.cells if c.type == "tetra"])
    used = np.unique(tets)
    remap = np.full(len(m.points), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return TetMesh(m.points[used, :3], remap[tets])
