"""Pictures of the meshes of the 3D experiments, for a figure in the paper.

Each picture shows the boundary triangulation of a set of tetrahedra: the whole mesh, or the
mesh with some tetrahedra removed to show a cut through it.  It is drawn in orthographic
projection with flat shading, and hidden faces are removed by drawing the faces from back to
front (painter's algorithm).  Only matplotlib is needed, and the PDF files are vector graphics.

    python plot_meshes.py                       # both figures, written to results/
    python plot_meshes.py --only team7          # only the TEAM 7 mesh

Figures:

* ``meshes_cube_slot``: (a) unstructured and (b) Kuhn mesh of the unit cube, each with the
  octant in front of the centre removed, and (c) unstructured and (d) Kuhn mesh of the slot
  domain of E4;
* ``mesh_team7``: a TEAM 7 mesh of E6: the surface meshes of the plate with its hole and of
  the coil, and the section of the mesh by the plane z = --team7-plane just below the plate,
  across the whole air box (the polygons in which this plane cuts the tetrahedra).

The defaults are meshes from the experiments that are coarse enough for their elements to be
visible in print: h = 0.18 and n = 6 for the cube (E2), h = 0.13 and n = 12 for the slot domain
(E4), and the coarsest TEAM 7 mesh (E6).  The numbers of tetrahedra are printed, for the
captions of Figures 6 and 11.
Gmsh versions may give slightly different unstructured meshes.
"""

import argparse
import os

import numpy as np

from common import (SLOT, gmsh_box_mesh, gmsh_cut_box_mesh, kuhn_cube_mesh,
                    kuhn_voxel_mesh, quiet, slot_mask)
from discrete_poincare.mesh3d import LOCAL_EDGES

# Light face colours, so that the edges stay visible after shading; they differ in lightness
# as well as in hue, so that the figures also work in greyscale.
BOUNDARY = "#e6e6e6"  # faces on the boundary of the domain
CUT = "#a8c8e8"       # faces exposed by removing tetrahedra, and plane sections
EDGE = "#333333"
REGION = {"plate": "#9c9c9c", "coil": "#e0a26a"}  # TEAM 7 conductors (aluminium, copper)
AMBIENT, DIFFUSE = 0.6, 0.4


def view_basis(azim, elev):
    """Unit vectors to the right, up and towards the viewer (angles in degrees, as in matplotlib)."""
    a, e = np.radians(azim), np.radians(elev)
    v = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0.0, 1.0], v)
    right /= np.linalg.norm(right)
    return right, np.cross(v, right), v


def surface(mesh, keep):
    """Boundary faces of the union of the tetrahedra selected by the mask ``keep``.

    Returns the faces (vertex indices), the tetrahedron on the inside of each face, the outward
    unit normals, and a mask of the faces on the boundary of the domain (the others are exposed
    by removing tetrahedra).
    """
    ft = mesh.face_tets
    k0 = (ft[:, 0] >= 0) & keep[np.maximum(ft[:, 0], 0)]
    k1 = (ft[:, 1] >= 0) & keep[np.maximum(ft[:, 1], 0)]
    sel = np.nonzero(k0 ^ k1)[0]
    inside = np.where(k0[sel], ft[sel, 0], ft[sel, 1])
    outside = np.where(k0[sel], ft[sel, 1], ft[sel, 0])
    F = mesh.faces[sel]
    X = mesh.vertices
    opposite = mesh.tets[inside].sum(axis=1) - F.sum(axis=1)  # the fourth vertex
    n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    n[np.einsum("ij,ij->i", n, X[F[:, 0]] - X[opposite]) < 0] *= -1
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return F, inside, n, outside < 0


def plane_section(mesh, axis, value):
    """Polygons (triangles and quadrilaterals) in which the plane x[axis] = value cuts the mesh."""
    X = mesh.vertices
    s = X[mesh.tets, axis] - value
    cut = np.any(s > 0, axis=1) & np.any(s < 0, axis=1)
    u, w = [k for k in range(3) if k != axis]
    polys = []
    for tet, st in zip(mesh.tets[cut], s[cut]):
        pts = np.array([X[tet[i]] + st[i] / (st[i] - st[j]) * (X[tet[j]] - X[tet[i]])
                        for i, j in LOCAL_EDGES if st[i] * st[j] < 0])
        c = pts.mean(axis=0)
        polys.append(pts[np.argsort(np.arctan2(pts[:, w] - c[w], pts[:, u] - c[u]))])
    return polys


def clip_to_box(poly, lo, hi):
    """Part of a convex polygon (in 3D) inside the box [lo, hi] (Sutherland-Hodgman)."""
    for axis in range(3):
        for bound, sign in ((lo[axis], 1.0), (hi[axis], -1.0)):
            if len(poly) == 0:
                return poly
            s = sign * (poly[:, axis] - bound)  # >= 0 inside
            out = []
            for i in range(len(poly)):
                p, q, sp, sq = poly[i], poly[(i + 1) % len(poly)], s[i], s[(i + 1) % len(poly)]
                if sp >= 0:
                    out.append(p)
                if sp * sq < 0:
                    out.append(p + sp / (sp - sq) * (q - p))
            poly = np.array(out).reshape(-1, 3)
    return poly


def draw(ax, polys, normals, colors, view, lw=0.25):
    """Draw the polygons (in 3D) that face the viewer, from back to front, with flat shading.

    Sorting by the depth of the centroids is reliable for the faces of one surface seen from
    outside, but not for two layers close to each other: draw such layers by separate calls,
    from back to front.
    """
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb
    right, up, v = view
    light = -0.4 * right + 0.8 * up + 0.6 * v  # from the upper left, in front
    light /= np.linalg.norm(light)
    front = np.nonzero(normals @ v > 1e-9)[0]
    depth = np.array([(polys[i] @ v).mean() for i in front])
    order = front[np.argsort(depth)]  # back to front
    rgb = np.array([to_rgb(colors[i]) for i in order])
    shade = AMBIENT + DIFFUSE * np.clip(normals[order] @ light, 0.0, None)
    ax.add_collection(PolyCollection([np.c_[polys[i] @ right, polys[i] @ up] for i in order],
                                     facecolors=np.clip(rgb * shade[:, None], 0, 1),
                                     edgecolors=EDGE, linewidths=lw, joinstyle="round"))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")


def centroids(mesh):
    return mesh.vertices[mesh.tets].mean(axis=1)


def cutaway(mesh, view, center=(0.5, 0.5, 0.5)):
    """Mask of the tetrahedra outside the octant in front of ``center`` (seen from the viewer)."""
    toward = np.sign(view[2])
    return ~np.all((centroids(mesh) - np.asarray(center)) * toward > 0, axis=1)


def picture(ax, mesh, keep, view, label, lw=0.25):
    F, _, n, on_boundary = surface(mesh, keep)
    colors = np.where(on_boundary, BOUNDARY, CUT)
    draw(ax, mesh.vertices[F], n, colors, view, lw=lw)
    ax.text(0.5, -0.02, label, transform=ax.transAxes, ha="center", va="top")


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # DejaVu Sans ships with matplotlib, so the figures look the same on every machine, and
    # TrueType embedding (pdf.fonttype 42) avoids Type 3 fonts in the PDF files
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    return plt


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {os.path.join(out, name)}.pdf/.png")


def cube_and_slot(args, plt):
    view = view_basis(args.azim, args.elev)
    meshes = [
        ("(a) unstructured, cube", gmsh_box_mesh(args.h_cube), True),
        ("(b) Kuhn, cube", kuhn_cube_mesh(args.n_cube), True),
        ("(c) unstructured, slot", gmsh_cut_box_mesh(args.h_slot, holes=SLOT), False),
        ("(d) Kuhn, slot", kuhn_voxel_mesh(slot_mask(args.n_slot), h=1.0 / args.n_slot), False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.9))
    for ax, (label, mesh, cut) in zip(axes, meshes):
        keep = cutaway(mesh, view) if cut else np.ones(mesh.num_tets, dtype=bool)
        picture(ax, mesh, keep, view, label)
        print(f"{label}: {mesh.num_tets} tetrahedra, {mesh.num_vertices} vertices, "
              f"maximal edge length {mesh.mesh_size():.3f}")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.1, wspace=0.08)
    save(fig, args.out, "meshes_cube_slot")
    plt.close(fig)


def team7(args, plt):
    from discrete_poincare import team7 as T7
    from e6_team7 import LEVELS
    hf, hc = LEVELS[args.team7_level]
    mesh, reg = T7.team7_mesh(h_fine=hf, h_coarse=hc)
    print(f"TEAM 7, h_fine = {hf}: {mesh.num_tets} tetrahedra, {mesh.num_vertices} vertices")
    view = view_basis(args.team7_azim, args.team7_elev)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    # the section lies below the conductors, which are seen from above: draw it first
    section = plane_section(mesh, 2, args.team7_plane)
    if args.team7_crop > 0:  # only the part of the section near the conductors
        lo = np.array([-args.team7_crop, -args.team7_crop, -1.0])
        hi = np.array([0.294 + args.team7_crop, 0.294 + args.team7_crop, 1.0])
        section = [q for q in (clip_to_box(p, lo, hi) for p in section) if len(q) >= 3]
    up = np.tile([0.0, 0.0, 1.0], (len(section), 1))
    draw(ax, section, up, [CUT] * len(section), view, lw=0.18)
    F, inside, n, _ = surface(mesh, reg["plate"] | reg["coil"])
    colors = [REGION["plate"] if reg["plate"][t] else REGION["coil"] for t in inside]
    draw(ax, mesh.vertices[F], n, colors, view, lw=0.18)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    save(fig, args.out, "mesh_team7")
    plt.close(fig)


FIGURES = {"cube_slot": cube_and_slot, "team7": team7}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    p.add_argument("--h-cube", type=float, default=0.18, help="gmsh mesh size for the cube")
    p.add_argument("--n-cube", type=int, default=6, help="Kuhn subdivisions of the cube")
    p.add_argument("--h-slot", type=float, default=0.13, help="gmsh mesh size for the slot domain")
    p.add_argument("--n-slot", type=int, default=12, help="Kuhn subdivisions for the slot domain")
    p.add_argument("--azim", type=float, default=-60.0, help="viewing azimuth in degrees")
    p.add_argument("--elev", type=float, default=28.0, help="viewing elevation in degrees")
    p.add_argument("--team7-level", type=int, default=0, help="index into e6_team7.LEVELS")
    p.add_argument("--team7-plane", type=float, default=-0.005,
                   help="z of the plane section shown below the plate (in metres)")
    p.add_argument("--team7-crop", type=float, default=0.0,
                   help="show the section up to this distance (in metres) from the plate; 0: all of it")
    p.add_argument("--team7-azim", type=float, default=-115.0)
    p.add_argument("--team7-elev", type=float, default=48.0)
    p.add_argument("--only", type=str, default=",".join(FIGURES),
                   help="comma-separated figures to draw, of " + ", ".join(FIGURES))
    p.add_argument("--no-team7", action="store_true", help="skip the TEAM 7 mesh")
    args = p.parse_args()
    quiet()
    plt = setup_matplotlib()
    for name in args.only.split(","):
        if name and not (name == "team7" and args.no_team7):
            FIGURES[name](args, plt)


if __name__ == "__main__":
    main()
