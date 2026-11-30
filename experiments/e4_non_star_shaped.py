"""E4: a contractible domain that is not star-shaped (the unit cube with a slot).

The collapse-based and strong-collapse operators need only (strong) collapsibility,
so they work here, as does the Whitney form based operator of the Lipschitz contraction
"sweep" (slide along x_1 to the plane x_1 = a_1 < 0.3, then cone; Definition 5.9).
The straight-cone operator needs star-shapedness and fails: the cones leave the domain
(coverage < 1) and the homotopy formula is violated.
The script reports, under refinement, the homotopy residuals, the operator norms
on exact 2- and 3-forms, and the norm ratio for a smooth exact 2-form, all
relative to H, the potential of smallest norm (a global solve, which works on any
contractible domain).
"""

import gc
import os

import numpy as np

from common import (SLOT, SLOT_CENTER, OperatorFamily, Timer, figure, gmsh_cut_box_mesh, kuhn_voxel_mesh,
                    has_value, legend_below, parser, plain_log_ticks, h_ticks, plot_series, quiet,
                    read_csv, save, slot_mask, write_csv)
from discrete_poincare import whitney3d as W
from discrete_poincare.norms3d import operator_norm
from e1_identities import residuals
from e3_runtime import FIELDS


def plot(rows, out):
    """Figure 8 of the paper: norms on exact 2- and 3-forms, as Figure 7 for the cube."""
    fig, axes = figure(2, 2, height=2.4)
    for i, k in enumerate((2, 3)):
        for j, fam in enumerate(["unstructured slot", "Kuhn slot"]):
            ax = axes[i, j]
            sub = [r for r in rows if r["mesh"] == fam and has_value(r, f"norm_exact_k{k}")]
            for name in dict.fromkeys(r["operator"] for r in sub):
                rr = sorted((r for r in sub if r["operator"] == name), key=lambda r: -r["h"])
                plot_series(ax, [r["h"] for r in rr], [r[f"norm_exact_k{k}"] for r in rr], name)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.invert_xaxis()
            plain_log_ticks(ax, "y")
            h_ticks(ax, [l for line in ax.get_lines() for l in line.get_xdata()])
            ax.set_xlabel("mesh size h")
            ax.set_ylabel(f"norm on exact {k}-forms")
            ax.set_title(f"{fam.split()[0]} meshes, k = {k}")
    nrow = legend_below(fig, axes[0, 1], ncol=3)
    save(fig, out, "e4_non_star_shaped", legend_rows=nrow)


def main():
    p = parser(__doc__)
    p.add_argument("--hs", type=str, default=None, help="comma-separated mesh sizes (unstructured)")
    p.add_argument("--ns", type=str, default=None, help="comma-separated Kuhn grid sizes")
    p.add_argument("--append", action="store_true", help="add the rows to an existing CSV file")
    args = p.parse_args()
    if args.replot:
        return plot(read_csv(os.path.join(args.out, "e4_non_star_shaped.csv")), args.out)
    quiet()
    hs, ns = ([0.25, 0.18, 0.13], [6, 12]) if args.quick else ([0.25, 0.18, 0.13, 0.09, 0.065],
                                                              [6, 12, 18, 24, 30])
    if args.hs is not None:
        hs = [float(v) for v in args.hs.split(",") if v]
    if args.ns is not None:
        ns = [int(v) for v in args.ns.split(",") if v]
    meshes = [("unstructured slot", lambda h=h: gmsh_cut_box_mesh(h, holes=SLOT)) for h in hs]
    meshes += [("Kuhn slot", lambda n=n: kuhn_voxel_mesh(slot_mask(n), h=1.0 / n)) for n in ns]
    rng = np.random.default_rng(0)
    path = os.path.join(args.out, "e4_non_star_shaped.csv")
    rows = read_csv(path) if args.append and os.path.exists(path) else []
    for label, make in meshes:
        mesh = make()
        names = ["bstar", "sweep", "collapse", "cone"]
        if label.startswith("Kuhn"):
            names.insert(names.index("cone"), "strong")
        fam = OperatorFamily(mesh, names, center=SLOT_CENTER, threads=args.threads)
        J = mesh.incidence()[1] @ W.de_rham(mesh, 1, FIELDS[1])
        M1 = W.mass_matrix(mesh, 1)
        hJ = fam.apply("bstar", 2, J)
        nH = np.sqrt(hJ @ M1 @ hJ)
        for name in names:
            row = {"mesh": label, "h": mesh.mesh_size(), "nt": mesh.num_tets, "operator": name}
            res = residuals(fam, name, rng)
            row["max_residual"] = max(res.values())
            with Timer() as tm:
                v = fam.apply(name, 2, J)
            row["norm_ratio_smooth"] = float(np.sqrt(v @ M1 @ v) / nH)
            if name != "bstar":  # setup and one application (for H: the solve only)
                row["setup"] = fam.setup[name]
            row["apply_time"] = tm.elapsed
            if name == "cone":
                row["min_coverage"] = float(fam.ops["cone"].coverage.min())
            else:  # norms only make sense for valid Poincare operators
                for k in (2, 3):
                    try:
                        ap, apT = fam.linear_map(name, k)
                        row[f"norm_exact_k{k}"] = operator_norm(mesh, k, ap, apT, bstar=fam.bstar(k))
                    except RuntimeError as err:
                        print(f"  !! {label} nt={mesh.num_tets} k={k} {name}: {err}", flush=True)
                        row[f"norm_exact_k{k}"] = np.nan
            fam._matrices = {key: A for key, A in fam._matrices.items() if key[0] != name}
            gc.collect()  # the matrices of the geometric operators are large
            rows.append(row)
            print(f"  {label:18s} nt={mesh.num_tets:7d} {name:14s} residual {row['max_residual']:.1e}"
                  f"  ratio {row['norm_ratio_smooth']:6.3f}"
                  + "".join(f"  ||P^{k}||={row[f'norm_exact_k{k}']:.4f}" for k in (2, 3)
                            if f"norm_exact_k{k}" in row), flush=True)
        write_csv(path, rows)  # after every mesh, so that a crash keeps the finished ones
        del fam
        gc.collect()
    for k in (2, 3):  # H must give the smallest norm on each mesh
        for nt in {r["nt"] for r in rows}:
            grp = [r for r in rows if r["nt"] == nt and has_value(r, f"norm_exact_k{k}")]
            ref = [r[f"norm_exact_k{k}"] for r in grp if r["operator"] == "bstar"]
            bad = [r["operator"] for r in grp if ref and not r[f"norm_exact_k{k}"] >= ref[0] * (1 - 1e-6)]
            if bad:
                print(f"  !! inconsistent or missing norms (k={k}, nt={nt}): {bad}", flush=True)
    write_csv(path, rows)
    plot(read_csv(path), args.out)


if __name__ == "__main__":
    main()
