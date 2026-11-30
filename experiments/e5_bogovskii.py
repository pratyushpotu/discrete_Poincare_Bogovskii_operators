"""E5: the discrete Bogovskii operator (Section 7) in 3D.

On spaces with vanishing traces (mean zero for k = 3), the cone-based Bogovskii
operator B is compared with H_0, the potential of smallest norm on the same spaces
(a global solve of (8.1) with vanishing traces), the minimal-norm reference.  Reported under refinement: the residual of
d B + B d = id, the traces of B u, the operator norms on exact 2- and 3-forms,
and runtimes.
"""

import gc
import os

import numpy as np

from common import (CENTER, Timer, figure, gmsh_box_mesh, kuhn_cube_mesh, legend_below, parser,
                    plain_log_ticks, h_ticks, plot_series, quiet, read_csv, save, slope_guide,
                    write_csv, BStarOperator, ConeBogovskii3D, generic_point)
from discrete_poincare.norms3d import operator_norm
from e1_identities import bogovskii_residuals


def plot(rows, out):
    """Figure 9 of the paper: norms of B and H_0 on exact 2- and 3-forms, as Figure 7."""
    fig, axes = figure(2, 2, height=2.4)
    for i, k in enumerate((2, 3)):
        for j, fam in enumerate(["unstructured", "Kuhn"]):
            ax = axes[i, j]
            rr = sorted((r for r in rows if r["family"] == fam and r["k"] == k), key=lambda r: -r["h"])
            hs_ = [r["h"] for r in rr]
            plot_series(ax, hs_, [r["norm_bstar_bc"] for r in rr], "bstar",
                        label=r"$\mathcal{H}_0$: reference")
            plot_series(ax, hs_, [r["norm_bogovskii"] for r in rr], "bogovskii")
            if k == 3 and hs_:  # the norms of B grow roughly like h^(-1/2)
                slope_guide(ax, hs_, 0.55 * rr[0]["norm_bogovskii"], -0.5, r"$h^{-1/2}$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.invert_xaxis()
            plain_log_ticks(ax, "y")
            h_ticks(ax, hs_)
            ax.set_xlabel("mesh size h")
            ax.set_ylabel(f"norm on exact {k}-forms")
            ax.set_title(f"{fam} meshes, k = {k}")
    nrow = legend_below(fig, axes[0, 0], ncol=2)
    save(fig, out, "e5_bogovskii", legend_rows=nrow)


def main():
    args = parser(__doc__).parse_args()
    if args.replot:
        return plot(read_csv(os.path.join(args.out, "e5_bogovskii.csv")), args.out)
    quiet()
    hs, ns = ([0.35, 0.25, 0.18], [4, 6]) if args.quick else ([0.35, 0.25, 0.18, 0.13, 0.09],
                                                             [4, 6, 8, 12, 16])
    meshes = [("unstructured", gmsh_box_mesh(h)) for h in hs]
    meshes += [("Kuhn", kuhn_cube_mesh(n)) for n in ns]
    rng = np.random.default_rng(0)
    rows = []
    for label, mesh in meshes:
        a = generic_point(mesh, CENTER)
        res = bogovskii_residuals(mesh, a, rng)
        with Timer() as t:
            B = ConeBogovskii3D(mesh, a, threads=args.threads)
        for k in (2, 3):
            H = BStarOperator(mesh, k, boundary=True)
            A = B.matrix(k)
            nb = operator_norm(mesh, k, lambda u: A @ u, lambda z: A.T @ z, boundary=True, bstar=H)
            nh = operator_norm(mesh, k, H, H.transpose, boundary=True, bstar=H)
            u = rng.standard_normal(mesh.num_simplices(k))
            with Timer() as ta:
                B.apply(k, u)
            with Timer() as th:
                H2 = BStarOperator(mesh, k, boundary=True)
                H2(u)
            rows.append({"family": label, "h": mesh.mesh_size(), "nt": mesh.num_tets, "k": k,
                         "residual": max(v for kk, v in res.items() if kk != "trace"),
                         "trace": res["trace"], "norm_bogovskii": nb, "norm_bstar_bc": nh,
                         "time_bogovskii": t.elapsed + ta.elapsed, "time_bstar_bc": th.elapsed})
            r = rows[-1]
            print(f"  {label:12s} nt={mesh.num_tets:7d} k={k} residual {r['residual']:.1e} "
                  f"trace {r['trace']:.1e}  ||B||={nb:.4f}  ||H_0||={nh:.4f}  "
                  f"time {r['time_bogovskii']:.2f}s vs {r['time_bstar_bc']:.2f}s", flush=True)
            del H, H2
        del B
        gc.collect()  # release the factorizations of this mesh before the next one
    write_csv(os.path.join(args.out, "e5_bogovskii.csv"), rows)

    plot(rows, args.out)


if __name__ == "__main__":
    main()
