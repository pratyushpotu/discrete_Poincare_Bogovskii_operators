"""E1: verification of the homotopy formulas d P + P d = id - pi in 3D.

For every operator and degree, the residual max |(d P^k + P^{k+1} d - id + pi^k) w| /
max |w| for a random cochain w, on unstructured (gmsh), structured (Kuhn) and
non-star-shaped (slot) meshes.  The Bogovskii operator is checked on the
spaces with vanishing traces (d B + B d = id).
"""

import os

import numpy as np

from common import (CENTER, SLOT, SLOT_CENTER, OperatorFamily, ConeBogovskii3D, generic_point,
                    gmsh_box_mesh, gmsh_cut_box_mesh, kuhn_cube_mesh, kuhn_voxel_mesh, parser,
                    print_table, quiet, slot_mask, write_csv)


def residuals(fam, name, rng):
    mesh = fam.mesh
    d = mesh.incidence()
    out = {}
    w = [rng.standard_normal(mesh.num_simplices(k)) for k in range(4)]
    P = lambda k, u: fam.apply(name, k, u)
    r = P(1, d[0] @ w[0]) - (w[0] - fam.pi0(name, w[0]))
    out["k=0"] = np.abs(r).max() / np.abs(w[0]).max()
    for k in (1, 2):
        r = d[k - 1] @ P(k, w[k]) + P(k + 1, d[k] @ w[k]) - w[k]
        out[f"k={k}"] = np.abs(r).max() / np.abs(w[k]).max()
    r = d[2] @ P(3, w[3]) - w[3]
    out["k=3"] = np.abs(r).max() / np.abs(w[3]).max()
    return out


def bogovskii_residuals(mesh, a, rng):
    B = ConeBogovskii3D(mesh, a)
    d = mesh.incidence()
    bnd = (mesh.boundary_vertices, mesh.boundary_edges, mesh.boundary_faces)
    w = []
    for k in range(4):
        x = rng.standard_normal(mesh.num_simplices(k))
        if k < 3:
            x[bnd[k]] = 0
        else:
            x -= x.sum() * mesh.volumes / mesh.volumes.sum()
        w.append(x)
    out = {"k=0": np.abs(B.apply(1, d[0] @ w[0]) - w[0]).max() / np.abs(w[0]).max()}
    for k in (1, 2):
        r = d[k - 1] @ B.apply(k, w[k]) + B.apply(k + 1, d[k] @ w[k]) - w[k]
        out[f"k={k}"] = np.abs(r).max() / np.abs(w[k]).max()
    out["k=3"] = np.abs(d[2] @ B.apply(3, w[3]) - w[3]).max() / np.abs(w[3]).max()
    out["trace"] = max(np.abs(B.apply(k, w[k])[bnd[k - 1]]).max() for k in (1, 2, 3))
    return out


def main():
    args = parser(__doc__).parse_args()
    quiet()
    rng = np.random.default_rng(0)
    h, n = (0.2, 6) if args.quick else (0.08, 18)
    cases = [
        ("unstructured box", gmsh_box_mesh(h), CENTER, ["bstar", "cone", "sweep", "collapse"]),
        ("Kuhn cube", kuhn_cube_mesh(n), CENTER, ["bstar", "cone", "sweep", "collapse", "strong"]),
        ("unstructured slot", gmsh_cut_box_mesh(h, holes=SLOT), SLOT_CENTER,
         ["bstar", "cone", "sweep", "collapse"]),
        ("Kuhn slot", kuhn_voxel_mesh(slot_mask(n), h=1.0 / n), SLOT_CENTER,
         ["bstar", "cone", "sweep", "collapse", "strong"]),
    ]
    rows = []
    for label, mesh, center, names in cases:
        fam = OperatorFamily(mesh, names, center=center, threads=args.threads)
        for name in names:
            row = {"mesh": label, "nt": mesh.num_tets, "operator": name}
            row.update(residuals(fam, name, rng))
            if name == "cone":
                row["min coverage"] = float(fam.ops["cone"].coverage.min())
            rows.append(row)
        if "slot" not in label:
            row = {"mesh": label, "nt": mesh.num_tets, "operator": "bogovskii"}
            row.update(bogovskii_residuals(mesh, generic_point(mesh, center), rng))
            rows.append(row)
    cols = ["mesh", "nt", "operator", "k=0", "k=1", "k=2", "k=3", "trace", "min coverage"]
    print_table(rows, cols, fmt={c: ".1e" for c in cols[3:8]})
    print("(the straight cone fails on the slot domains, which are not star-shaped: coverage < 1;\n"
          " the sweep, a Lipschitz contraction, works on all of them)")
    write_csv(os.path.join(args.out, "e1_identities.csv"), rows)


if __name__ == "__main__":
    main()
