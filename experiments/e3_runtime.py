"""E3: runtime of the discrete Poincare operators against the global solve for H.

For k = 2 (and k = 3 with --k3) a potential of a smooth exact form J = d R^{k-1}(A)
is computed on meshes of increasing size.  For each method the script records the
setup time (mesh-independent preprocessing, factorization or collapse
sequence), the time of one application, and the norm ratio
||P J|| / ||H J|| to the minimal-norm potential H J.

Methods:
  bstar        H, the potential of smallest norm: global solve of (8.1), sparse direct
               solver (PARDISO if installed)
  bstar-iter   the same with MINRES and a block Riesz-map preconditioner (--iterative)
  collapse     collapse-based operator (Definition 4.3, outside in), O(N) application
  cone         straight-cone operator (skipped above --cone-max-tets)
  strong       strong-collapse operator (Kuhn meshes only)
"""

import gc
import os

import numpy as np

from common import (OperatorFamily, Timer, figure, gmsh_box_mesh, kuhn_cube_mesh, parser,
                    plain_log_ticks, plot_series, quiet, read_csv, save, slope_guide, write_csv,
                    BStarOperator, available_direct_backends)
from discrete_poincare import whitney3d as W

PI = np.pi
FIELDS = {
    1: lambda x: np.stack([np.sin(PI * x[:, 1]) * x[:, 2], np.cos(PI * x[:, 2]) * x[:, 0],
                           np.sin(PI * x[:, 0] * x[:, 1])], 1),
    2: lambda x: np.stack([x[:, 1] * np.cos(PI * x[:, 2]), np.sin(PI * x[:, 0]) * x[:, 2],
                           x[:, 0] * x[:, 1] * x[:, 2]], 1),
}


def run_mesh(label, mesh, k, names, args, rows):
    J = mesh.incidence()[k - 1] @ W.de_rham(mesh, k - 1, FIELDS[k - 1])
    M = W.mass_matrix(mesh, k - 1)
    norm = lambda v: float(np.sqrt(v @ (M @ v)))
    base = {"family": label, "nt": mesh.num_tets, "h": mesh.mesh_size(), "k": k}
    out = {}

    def record(method, setup, apply, v, **extra):
        out[method] = v
        rows.append(dict(base, method=method, setup=setup, apply=apply, total=setup + apply,
                         norm=norm(v), **extra))

    # H: global solve of (8.1), direct
    with Timer() as t:
        H = BStarOperator(mesh, k)
    with Timer() as ta:
        h = H(J)
    record("bstar", t.elapsed, ta.elapsed, h, backend=available_direct_backends()[0],
           solver=H.solver_used)
    if args.iterative:
        with Timer() as t:
            Hi = BStarOperator(mesh, k, solver="iterative", rtol=1e-8)
        with Timer() as ta:
            hi = Hi(J)
        record("bstar-iter", t.elapsed, ta.elapsed, hi, iterations=Hi.iterations)
    # explicit operators
    fam = OperatorFamily(mesh, [n for n in names if n != "bstar"], threads=args.threads)
    for name in fam.ops:
        with Timer() as ta:
            v = fam.apply(name, k, J)
        record(name, fam.setup[name], ta.elapsed, v)
    nh = norm(h)
    for r in rows[-len(out):]:
        r["norm_ratio"] = r["norm"] / nh
        r["dP_residual"] = float(np.abs(mesh.incidence()[k - 1] @ out[r["method"]] - J).max()
                                 / np.abs(J).max())
    for r in rows[-len(out):]:
        print(f"  {label:12s} nt={r['nt']:8d} k={k} {r['method']:14s} setup {r['setup']:8.3f}s "
              f"apply {r['apply']:8.4f}s  ratio {r['norm_ratio']:6.3f}", flush=True)


def plot(rows, out):
    ks = sorted({r["k"] for r in rows})
    for k in ks:
        fig, axes = figure(1, 2, height=2.8)
        for j, fam in enumerate(["unstructured", "Kuhn"]):
            ax = axes[0, j]
            sub = [r for r in rows if r["family"] == fam and r["k"] == k]
            nts = sorted({r["nt"] for r in sub})
            for method in dict.fromkeys(r["method"] for r in sub):
                rr = sorted((r for r in sub if r["method"] == method), key=lambda r: r["nt"])
                plot_series(ax, [r["nt"] for r in rr], [r["total"] for r in rr], method)
            ymin = min(r["total"] for r in sub)
            slope_guide(ax, nts, ymin, 1.0, "N")
            slope_guide(ax, nts, 3 * ymin, 4 / 3, r"N$^{4/3}$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            plain_log_ticks(ax)
            ax.set_xlabel("number of tetrahedra N")
            ax.set_ylabel("time for one potential [s]")
            ax.set_title(f"{fam} meshes, k = {k}")
        # legend with every method that appears in either panel
        handles, labels = [], []
        for ax in axes[0]:
            for hnd, lab in zip(*ax.get_legend_handles_labels()):
                if lab not in labels:
                    handles.append(hnd)
                    labels.append(lab)
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
        save(fig, out, f"e3_runtime_k{k}", legend_rows=int(np.ceil(len(labels) / 3)))


def main():
    p = parser(__doc__)
    p.add_argument("--k3", action="store_true", help="also run k = 3")
    p.add_argument("--iterative", action="store_true", help="include the MINRES solver for H")
    p.add_argument("--cone-max-tets", type=int, default=200_000,
                   help="skip the straight cones on larger meshes")
    p.add_argument("--hs", type=str, default=None, help="comma-separated mesh sizes (unstructured)")
    p.add_argument("--ns", type=str, default=None, help="comma-separated Kuhn grid sizes")
    args = p.parse_args()
    if args.replot:
        return plot(read_csv(os.path.join(args.out, "e3_runtime.csv")), args.out)
    quiet()
    print("direct solver backend:", available_direct_backends()[0])
    if args.quick:
        hs, ns = [0.2, 0.14, 0.1], [6, 10, 14]
    else:
        hs, ns = [0.1, 0.07, 0.05, 0.035, 0.025, 0.018], [10, 16, 24, 32, 40, 50]
    if args.hs:
        hs = [float(v) for v in args.hs.split(",")]
    if args.ns:
        ns = [int(v) for v in args.ns.split(",")]
    ks = [2, 3] if args.k3 else [2]
    # warm up: numba kernels and the direct solver library are loaded before timing
    warm = kuhn_cube_mesh(2)
    for k in ks:
        run_mesh("warm-up", warm, k, ["bstar", "collapse", "cone", "strong"],
                 args, [])
    rows = []
    for h in hs:
        mesh = gmsh_box_mesh(h)
        names = ["bstar", "collapse"]
        if mesh.num_tets <= args.cone_max_tets:
            names.append("cone")
        for k in ks:
            run_mesh("unstructured", mesh, k, names, args, rows)
            gc.collect()  # release the factorizations of this mesh before the next one
    for n in ns:
        mesh = kuhn_cube_mesh(n)
        names = ["bstar", "collapse", "strong"]
        if mesh.num_tets <= args.cone_max_tets:
            names.append("cone")
        for k in ks:
            run_mesh("Kuhn", mesh, k, names, args, rows)
            gc.collect()
    write_csv(os.path.join(args.out, "e3_runtime.csv"), rows)

    plot(rows, args.out)


if __name__ == "__main__":
    main()
