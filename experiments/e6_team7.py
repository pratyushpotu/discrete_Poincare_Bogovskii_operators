"""E6: source fields for TEAM problem 7.

Find H_s with curl H_s = J_h, where J_h = d T_h is the exactly closed coil source
(team7.py), on the TEAM 7 air box.  The box is convex, so all operators except the
strong collapse (which needs a structured mesh) apply.  Compared:

  T_h            the current vector potential used to build J_h (supported in the coil
                 and its window; available here only because J has this simple form)
  bstar          H J_h, by a global solve of (8.1) (direct; MINRES with --iterative): the minimal-norm H_s,
                 which approximates the free-space (Biot-Savart) field of the coil
  collapse       collapse-based operator (Definition 4.3, outside in), O(N)
  cone           straight cones from the coil centre

Reported: setup and application times, ||H_s|| over the box and over the
aluminium plate (relative to H J_h), the residual of curl H_s = J_h,
and B_z = mu_0 H_z along the TEAM 7 line A1-B1 (y = 72 mm, z = 34 mm),
compared with the Biot-Savart field of the coil, together with the relative
L^2 difference from the Biot-Savart field over the air gap between plate and
coil.  The gap measure converges more regularly than pointwise values,
because the lowest-order fields jump from element to element.  The paper reports only
the times (Table 1); at the end, the script prints the rows of that table (in LaTeX).

    python e6_team7.py            # the four meshes of the paper
    python e6_team7.py --replot   # redraw the A1-B1 figure and reprint the table from the CSV files
"""

import gc
import os

import numpy as np

from common import (OperatorFamily, Timer, figure, parser, plot_series, quiet, read_csv, save,
                    write_csv, BStarOperator)
from discrete_poincare import team7 as T7
from discrete_poincare import whitney3d as W

MU0 = 4e-7 * np.pi
LEVELS = [(0.025, 0.1), (0.018, 0.075), (0.013, 0.055), (0.009, 0.04), (0.0065, 0.03)]


def gap_quadrature(mesh, reg):
    """Quadrature (tets, barycentric coordinates, weights, points) on the air gap between the
    plate and the coil: 0.019 < z < 0.049 above the plate."""
    c = mesh.barycenters(3)
    gap = reg["air"] & (c[:, 2] > 0.019) & (c[:, 2] < 0.049) & np.all((c[:, :2] > 0) & (c[:, :2] < 0.294), 1)
    t = np.flatnonzero(gap)
    bary, w = W.tet_quadrature(2)
    tets = np.repeat(t, len(w))
    B = np.tile(bary, (len(t), 1))
    pts = np.einsum("qi,tic->tqc", bary, mesh.vertices[mesh.tets[t]]).reshape(-1, 3)
    wts = (mesh.volumes[t][:, None] * w[None, :]).ravel()
    return tets, B, wts, pts


def region_norm(mesh, Mloc, H, mask):
    c = H[mesh.tet_edges[mask]]
    return float(np.sqrt(np.einsum("ti,tij,tj->", c, Mloc[mask], c)))


def plot(prof, out):
    """mu_0 H_{s,z} on A1-B1 (finest mesh) from the rows of e6_team7_A1B1.csv."""
    x = np.array([r["x_mm"] for r in prof])
    bs = np.array([r["biot_savart_mT"] for r in prof])
    fig, axes = figure(1, 2, height=2.8)
    for j, names in enumerate([["bstar"], ["T_h", "collapse", "cone"]]):
        ax = axes[0, j]
        ax.plot(x, bs, color="#222222", lw=1.2, label="Biot\u2013Savart")
        for name in names:
            if name not in prof[0]:
                continue
            y = np.array([r[name] for r in prof])
            if name == "T_h":
                ax.plot(x, y, color="#8a8a8a", lw=1.4, ls="--", label=r"$T_h$ (current potential)")
            else:
                plot_series(ax, x, y, name, markevery=12)
        ax.set_xlabel("x [mm] on A1\u2013B1 (y = 72 mm, z = 34 mm)")
        ax.set_ylabel(r"$\mu_0 H_{s,z}$ [mT]")
        ax.set_title(r"minimal-norm source field $\mathcal{H}J_h$" if j == 0 else "other source fields")
    handles, labels = [], []
    for ax in axes[0]:
        for hnd, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(hnd)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    save(fig, out, "e6_team7_A1B1", legend_rows=int(np.ceil(len(labels) / 3)))


def table(rows):
    """Print the rows of Table 1: N and the time for one source field (setup and application)."""
    for nt in sorted({r["nt"] for r in rows}):
        t = {r["method"]: r["total"] for r in rows if r["nt"] == nt}
        if all(m in t for m in ("bstar", "collapse", "cone")):
            print(f"{nt} & {t['bstar']:.2f} & {t['collapse']:.2f} & {t['cone']:.2f} \\\\")


def main():
    p = parser(__doc__)
    p.add_argument("--levels", type=int, default=4, help="number of refinement levels (max 5)")
    p.add_argument("--iterative", action="store_true", help="include the MINRES solver for H")
    p.add_argument("--cone-max-tets", type=int, default=400_000,
                   help="skip the straight cones on larger meshes")
    args = p.parse_args()
    if args.replot:
        plot(read_csv(os.path.join(args.out, "e6_team7_A1B1.csv")), args.out)
        table(read_csv(os.path.join(args.out, "e6_team7.csv")))
        return
    quiet()
    levels = LEVELS[:2] if args.quick else LEVELS[:args.levels]
    xs = np.linspace(0.0, 0.288, 145)
    line = np.stack([xs, np.full_like(xs, 0.072), np.full_like(xs, 0.034)], 1)
    Hbs = T7.biot_savart(line)
    rows, profiles = [], {}
    for hf, hc in levels:
        with Timer() as tm:
            mesh, reg = T7.team7_mesh(h_fine=hf, h_coarse=hc)
        Th = W.de_rham(mesh, 1, T7.current_potential, degree=6)
        J = mesh.incidence()[1] @ Th
        Mloc = W.local_mass_matrices(mesh, 1)
        M1 = W.mass_matrix(mesh, 1)
        print(f"TEAM 7 mesh h_fine={hf}: {mesh.num_tets} tets ({tm.elapsed:.1f}s to mesh)", flush=True)
        fields, times = {"T_h": Th}, {"T_h": (0.0, 0.0)}
        with Timer() as t:
            H = BStarOperator(mesh, 2)
        with Timer() as ta:
            fields["bstar"] = H(J)
        times["bstar"] = (t.elapsed, ta.elapsed)
        if args.iterative:
            with Timer() as t:
                Hi = BStarOperator(mesh, 2, solver="iterative", rtol=1e-8)
            with Timer() as ta:
                fields["bstar-iter"] = Hi(J)
            times["bstar-iter"] = (t.elapsed, ta.elapsed)
        names = ["collapse"]
        if mesh.num_tets <= args.cone_max_tets:
            names.append("cone")
        del H  # release the factorization before the explicit operators are set up
        gc.collect()
        fam = OperatorFamily(mesh, names, center=T7.COIL_CENTER, threads=args.threads)
        for name in names:
            with Timer() as ta:
                fields[name] = fam.apply(name, 2, J)
            times[name] = (fam.setup[name], ta.elapsed)
        del fam
        gc.collect()
        # quality measures
        ref = fields["bstar"]
        n_all = np.sqrt(ref @ M1 @ ref)
        n_plate = region_norm(mesh, Mloc, ref, reg["plate"])
        tets, bary = T7.locate(mesh, line)
        gt, gb, gw, gp = gap_quadrature(mesh, reg)
        Hbs_gap = T7.biot_savart(gp)
        n_bs_gap = np.sqrt(np.sum(gw[:, None] * Hbs_gap ** 2))
        for name, Hs in fields.items():
            res = np.abs(mesh.incidence()[1] @ Hs - J).max() / np.abs(J).max()
            Hz = W.evaluate(mesh, 1, Hs, tets, bary)[:, 2]
            profiles[(mesh.num_tets, name)] = MU0 * Hz * 1e3
            row = {"nt": mesh.num_tets, "h_fine": hf, "method": name,
                   "setup": times[name][0], "apply": times[name][1],
                   "total": times[name][0] + times[name][1],
                   "norm_ratio_box": float(np.sqrt(Hs @ M1 @ Hs) / n_all),
                   "norm_ratio_plate": region_norm(mesh, Mloc, Hs, reg["plate"]) / n_plate,
                   "curl_residual": float(res),
                   "rel_diff_biot_savart_A1B1": float(np.linalg.norm(Hz - Hbs[:, 2])
                                                      / np.linalg.norm(Hbs[:, 2])),
                   "rel_L2_diff_biot_savart_gap": float(np.sqrt(np.sum(
                       gw[:, None] * (W.evaluate(mesh, 1, Hs, gt, gb) - Hbs_gap) ** 2)) / n_bs_gap)}
            rows.append(row)
            print(f"  {name:14s} setup {row['setup']:7.2f}s apply {row['apply']:8.4f}s  "
                  f"||H_s||/||H J|| box {row['norm_ratio_box']:6.3f} plate {row['norm_ratio_plate']:7.3f}"
                  f"  vs Biot-Savart: A1-B1 {row['rel_diff_biot_savart_A1B1']:.3f}"
                  f" gap {row['rel_L2_diff_biot_savart_gap']:.3f}", flush=True)
    write_csv(os.path.join(args.out, "e6_team7.csv"), rows)
    nt = max(n for n, _ in profiles)
    prof = [dict(x_mm=1e3 * x, biot_savart_mT=MU0 * hb * 1e3,
                 **{name: profiles[(nt, name)][i] for (n, name) in profiles if n == nt})
            for i, (x, hb) in enumerate(zip(xs, Hbs[:, 2]))]
    write_csv(os.path.join(args.out, "e6_team7_A1B1.csv"), prof)
    plot(prof, args.out)
    table(rows)


if __name__ == "__main__":
    main()
