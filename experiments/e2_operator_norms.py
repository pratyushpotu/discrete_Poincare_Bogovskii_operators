"""E2: L^2 operator norms of the discrete Poincare operators under mesh refinement.

For k = 2, 3 the norm sup ||P^k u|| / ||u|| over exact forms u in d V_h^{k-1} is
computed with Lanczos (norms3d.operator_norm).  The operator H of (8.1) gives the
discrete Poincare constant, the smallest value any potential can achieve.  On
exact 1-forms every operator gives P^1 d w = w - pi^0 w, so k = 1 only measures
the point evaluation pi^0 and is reported with --with-k1.  --full also reports
the norms on all of V_h^k.

Families: unstructured gmsh meshes of the unit cube, and Kuhn grids of the unit cube
(where the strong-collapse operator is also available).
"""

import gc
import os

import numpy as np

from common import (OperatorFamily, Timer, figure, gmsh_box_mesh, kuhn_cube_mesh, legend_below,
                    has_value, parser, plain_log_ticks, h_ticks, plot_series, quiet, read_csv, save,
                    write_csv)
from discrete_poincare.norms3d import operator_norm


def check_minimal(group, key="norm_exact", ref="bstar"):
    """H gives the minimal-norm potential: flag any norm below it."""
    vals = {r["operator"]: r[key] for r in group}
    for r in group:
        r["consistent"] = bool(np.isfinite(r[key]) and r[key] >= vals[ref] * (1 - 1e-6))
        if not r["consistent"]:
            print(f"  !! inconsistent: ||{r['operator']}|| = {r[key]:.4f} < ||H|| = {vals[ref]:.4f}"
                  if np.isfinite(r[key]) else f"  !! missing value for {r['operator']}", flush=True)


def run_family(label, meshes, names, ks, full, threads, rows):
    for mesh in meshes:
        fam = OperatorFamily(mesh, names, threads=threads)
        for k in ks:
            H = fam.bstar(k)
            first = len(rows)
            for name in names:
                with Timer() as t:
                    try:
                        ap, apT = fam.linear_map(name, k)
                        nrm = operator_norm(mesh, k, ap, apT, exact=True, bstar=H)
                        nfull = operator_norm(mesh, k, ap, apT, exact=False) if full else np.nan
                    except RuntimeError as err:  # a failed solve is reported, not hidden
                        print(f"  !! {label} nt={mesh.num_tets} k={k} {name}: {err}", flush=True)
                        nrm = nfull = np.nan
                rows.append({"family": label, "h": mesh.mesh_size(), "nt": mesh.num_tets, "k": k,
                             "operator": name, "norm_exact": nrm, "norm_full": nfull,
                             "seconds": t.elapsed})
                print(f"  {label:12s} nt={mesh.num_tets:7d} k={k} {name:14s} "
                      f"||P||_exact={nrm:8.4f}" + (f"  ||P||={nfull:8.4f}" if full else "")
                      + f"  ({t.elapsed:.1f}s)", flush=True)
            check_minimal(rows[first:])
        del fam, H
        gc.collect()  # release the factorizations of this mesh before the next one


def plot(rows, out):
    fams = ["unstructured", "Kuhn"]
    ks = sorted({r["k"] for r in rows if r["k"] >= 2})
    fig, axes = figure(len(ks), 2, height=2.4)
    for i, k in enumerate(ks):
        for j, fam in enumerate(fams):
            ax = axes[i, j]
            sub = [r for r in rows if r["family"] == fam and r["k"] == k and has_value(r, "norm_exact")]
            for name in dict.fromkeys(r["operator"] for r in sub):
                rr = sorted((r for r in sub if r["operator"] == name), key=lambda r: -r["h"])
                plot_series(ax, [r["h"] for r in rr], [r["norm_exact"] for r in rr], name)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.invert_xaxis()
            plain_log_ticks(ax, "y")
            h_ticks(ax, [l for line in ax.get_lines() for l in line.get_xdata()])
            ax.set_xlabel("mesh size h")
            ax.set_ylabel(f"norm on exact {k}-forms")
            ax.set_title(f"{fam} meshes, k = {k}")
    rows_leg = legend_below(fig, axes[0, 1], ncol=3)
    save(fig, out, "e2_operator_norms", legend_rows=rows_leg)


def main():
    p = parser(__doc__)
    p.add_argument("--with-k1", action="store_true",
                   help="also report k = 1 (this only measures the point evaluation pi^0)")
    p.add_argument("--full", action="store_true", help="also compute the norms on all of V_h^k")
    p.add_argument("--hs", type=str, default=None, help="comma-separated mesh sizes (unstructured)")
    p.add_argument("--ns", type=str, default=None, help="comma-separated Kuhn grid sizes")
    args = p.parse_args()
    if args.replot:
        return plot(read_csv(os.path.join(args.out, "e2_operator_norms.csv")), args.out)
    quiet()
    if args.quick:
        hs, ns = [0.35, 0.25, 0.18], [3, 4, 6]
    else:
        hs, ns = [0.35, 0.25, 0.18, 0.13, 0.09, 0.065], [4, 6, 8, 12, 16, 24]
    if args.hs:
        hs = [float(v) for v in args.hs.split(",")]
    if args.ns:
        ns = [int(v) for v in args.ns.split(",")]
    ks = [1, 2, 3] if args.with_k1 else [2, 3]
    rows = []
    base = ["bstar", "cone", "collapse"]
    run_family("unstructured", [gmsh_box_mesh(h) for h in hs], base, ks, args.full,
               args.threads, rows)
    run_family("Kuhn", [kuhn_cube_mesh(n) for n in ns], base + ["strong"], ks, args.full,
               args.threads, rows)
    write_csv(os.path.join(args.out, "e2_operator_norms.csv"), rows)

    plot(rows, args.out)


if __name__ == "__main__":
    main()
