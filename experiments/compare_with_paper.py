"""Compare a run of the experiments with the data of the paper (results/paper).

    python compare_with_paper.py ../results/run                  # against ../results/paper
    python compare_with_paper.py ../results/run --ref OTHER_DIR

For each figure and table of Section 8, it reports how the new results differ from those of
the paper: the numbers of tetrahedra of the meshes (unstructured meshes depend on the Gmsh
version), the relative differences of the norms (Figures 7 to 9; the norms do not depend on
the machine), the ratios of the times (Figure 10 and Table 1; the times do), and the largest
residuals of the homotopy formulas (Section 8.2).  The rows of Table 1 are printed for both
runs.
"""

import argparse
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def mesh_sizes(rows, family_key):
    sizes = {}
    for r in rows:
        sizes.setdefault(r[family_key], set()).add(int(r["nt"]))
    return {f: sorted(s) for f, s in sizes.items()}


def by_mesh(rows, family_key, keys, other):
    """{(family, mesh, *keys): row}.  A mesh is identified by its index in its family if both
    runs have the same number of meshes in that family (unstructured meshes of the same size
    can differ slightly between Gmsh versions), and by its number of tetrahedra otherwise."""
    mine, theirs = mesh_sizes(rows, family_key), mesh_sizes(other, family_key)
    out = {}
    for r in rows:
        fam, nt = r[family_key], int(r["nt"])
        same_count = len(mine[fam]) == len(theirs.get(fam, []))
        mesh = mine[fam].index(nt) if same_count else f"N={nt}"
        out[(fam, mesh) + tuple(r[k] for k in keys)] = r
    return out


def mesh_report(new, ref, family_key):
    out = []
    for fam in sorted({r[family_key] for r in ref}):
        a = sorted({int(r["nt"]) for r in ref if r[family_key] == fam})
        b = sorted({int(r["nt"]) for r in new if r[family_key] == fam})
        if a == b:
            out.append(f"  {fam}: the same meshes (N = {a[0]} to {a[-1]})")
        else:
            out.append(f"  {fam}: N = {b} instead of {a}")
    return out


def rel_diff(new, ref, columns):
    """Largest relative difference of the columns over the rows present in both runs."""
    worst, count = 0.0, 0
    for key, r in ref.items():
        if key not in new:
            continue
        for c in columns:
            x, y = num(new[key].get(c)), num(r.get(c))
            if np.isfinite(x) and np.isfinite(y) and y != 0:
                worst = max(worst, abs(x - y) / abs(y))
                count += 1
    return worst, count


def verdict(worst, count):
    if count == 0:
        return "no common rows (different meshes, e.g. a --quick run?)"
    if worst < 1e-6:
        return f"the same up to rounding (largest relative difference {worst:.1e})"
    if worst < 0.01:
        return f"differences below 1% (largest {100 * worst:.2f}%), not visible in the figure"
    return f"differences up to {100 * worst:.1f}%: compare the figures"


def time_ratios(new, ref, column):
    ratios = [num(new[k].get(column)) / num(r.get(column)) for k, r in ref.items()
              if k in new and num(r.get(column)) > 0 and num(new[k].get(column)) > 0]
    if not ratios:
        return "no common rows"
    return (f"new/paper from {min(ratios):.2f} to {max(ratios):.2f} "
            f"(median {np.median(ratios):.2f}, {len(ratios)} times)")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("new", help="folder with the CSV files of the new run")
    p.add_argument("--ref", default=os.path.join(HERE, "..", "results", "paper"),
                   help="folder with the data of the paper (default: results/paper)")
    args = p.parse_args()

    def pair(name):
        new, ref = load(args.new, name), load(args.ref, name)
        if new is None or ref is None:
            print(f"  {name}: missing in {'the new run' if new is None else 'the reference'}")
        return new, ref

    print("Section 8.2 (E1): largest residuals of the homotopy formulas")
    new, ref = pair("e1_identities.csv")
    if new and ref:
        cols = ["k=0", "k=1", "k=2", "k=3"]
        for op in dict.fromkeys(r["operator"] for r in ref):
            worst = {}
            for name, rows in (("new", new), ("paper", ref)):
                vals = [num(r[c]) for r in rows if r["operator"] == op and "slot" not in r["mesh"]
                        for c in cols]
                worst[name] = max([v for v in vals if np.isfinite(v)], default=np.nan)
            print(f"  {op:10s} cube meshes: {worst['new']:.1e} (paper {worst['paper']:.1e})")

    print("\nFigure 7 (E2): norms on the cube")
    new, ref = pair("e2_operator_norms.csv")
    if new and ref:
        print("\n".join(mesh_report(new, ref, "family")))
        print("  norms: " + verdict(*rel_diff(by_mesh(new, "family", ["k", "operator"], ref),
                                              by_mesh(ref, "family", ["k", "operator"], new),
                                              ["norm_exact"])))

    print("\nFigure 8 (E4): norms on the slot domain")
    new, ref = pair("e4_non_star_shaped.csv")
    if new and ref:
        print("\n".join(mesh_report(new, ref, "mesh")))
        print("  norms: " + verdict(*rel_diff(by_mesh(new, "mesh", ["operator"], ref),
                                              by_mesh(ref, "mesh", ["operator"], new),
                                              ["norm_exact_k2", "norm_exact_k3"])))

    print("\nFigure 9 (E5): norms of the Bogovskii operator")
    new, ref = pair("e5_bogovskii.csv")
    if new and ref:
        print("\n".join(mesh_report(new, ref, "family")))
        print("  norms: " + verdict(*rel_diff(by_mesh(new, "family", ["k"], ref),
                                              by_mesh(ref, "family", ["k"], new),
                                              ["norm_bogovskii", "norm_bstar_bc"])))

    print("\nFigure 10 (E3): times on the cube")
    new, ref = pair("e3_runtime.csv")
    if new and ref:
        print("\n".join(mesh_report(new, ref, "family")))
        print("  times: " + time_ratios(by_mesh(new, "family", ["k", "method"], ref),
                                        by_mesh(ref, "family", ["k", "method"], new), "total"))

    print("\nTable 1 (E6): times for TEAM problem 7 (N & H & P_C & P_W)")
    new, ref = pair("e6_team7.csv")
    if new and ref:
        for name, rows in (("paper", ref), ("new", new)):
            for nt in sorted({int(r["nt"]) for r in rows}):
                t = {r["method"]: num(r["total"]) for r in rows if int(r["nt"]) == nt}
                if all(m in t for m in ("bstar", "collapse", "cone")):
                    print(f"  {name:5s} {nt} & {t['bstar']:.2f} & {t['collapse']:.2f} & "
                          f"{t['cone']:.2f} \\\\")


if __name__ == "__main__":
    main()
