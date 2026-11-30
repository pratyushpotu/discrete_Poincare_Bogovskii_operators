"""Shared helpers for the 3D experiments: meshes, operators, timing and output."""

import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np

# Make the package in ../src importable without installing it.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# The experiment scripts import these names from here.
from discrete_poincare.mesh3d import (gmsh_box_mesh, gmsh_cut_box_mesh, kuhn_cube_mesh,  # noqa: E402,F401
                                      kuhn_voxel_mesh)
from discrete_poincare.baselines3d import BStarOperator, available_direct_backends  # noqa: E402,F401
from discrete_poincare.collapse3d import CollapsePoincare3D  # noqa: E402
from discrete_poincare.strong3d import StrongCollapsePoincare3D  # noqa: E402
from discrete_poincare.geometric3d import (ConePoincare3D, ConeBogovskii3D, SweepPoincare3D,  # noqa: E402,F401
                                           generic_point)

CENTER = np.array([0.5, 0.5, 0.5])
SLOT = [((0.3, -0.1, 0.45), (1.1, 0.9, 0.55))]  # slot cut into the unit cube (gmsh)


SLOT_CENTER = np.array([0.15, 0.5, 0.5])  # inside the slot domain


def slot_mask(n):
    """Kuhn voxels of the unit cube minus the slot [0.3, 1] x [0, 0.9] x [0.45, 0.55] (rounded)."""
    m = np.ones((n, n, n), dtype=bool)
    m[int(round(0.3 * n)):, : int(round(0.9 * n)),
      int(np.floor(0.45 * n)): int(np.ceil(0.55 * n))] = False
    return m


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="small meshes (a few minutes in total)")
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"),
                   help="output directory for CSV files and figures")
    p.add_argument("--threads", type=int, default=None, help="threads for the geometric operators")
    p.add_argument("--replot", action="store_true",
                   help="only redraw the figures from the CSV files already in --out")
    return p


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


def read_csv(path):
    """Rows of a CSV file written by ``write_csv``, with numbers converted back."""
    def conv(v):
        for t in (int, float):
            try:
                return t(v)
            except ValueError:
                pass
        return v
    with open(path, newline="") as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def has_value(row, key):
    """True if ``row[key]`` is a number other than NaN (CSV rows store missing values as '')."""
    v = row.get(key)
    return isinstance(v, (int, float)) and not (isinstance(v, float) and np.isnan(v))


def write_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.relpath(path)}")


def print_table(rows, cols, fmt=None):
    fmt = fmt or {}
    widths = {c: max(len(c), 10) for c in cols}
    print("  ".join(f"{c:>{widths[c]}}" for c in cols))
    for r in rows:
        out = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = format(v, fmt.get(c, ".4g"))
            out.append(f"{str(v):>{widths[c]}}")
        print("  ".join(out))


class OperatorFamily:
    """Uniform access (apply, transpose, timings) to all discrete Poincare operators on a mesh.

    names: "bstar" (potential of smallest norm, by a global solve), "cone" (straight cones), "sweep" (Lipschitz
    contraction: slide along x_1 to the plane x_1 = a_1, then cone; Definition 5.9),
    "collapse" (collapse from the outside in; Definition 4.3), "strong" (strong collapse,
    structured meshes only).
    """

    def __init__(self, mesh, names, center=CENTER, threads=None):
        self.mesh = mesh
        self.ops, self.setup = {}, {}
        self._bstar = {}
        for name in names:
            with Timer() as t:
                if name == "bstar":
                    op = None  # built per degree on demand
                elif name == "cone":
                    op = ConePoincare3D(mesh, generic_point(mesh, center), threads=threads)
                elif name == "sweep":
                    op = SweepPoincare3D(mesh, generic_point(mesh, center), axis=0, threads=threads)
                elif name == "collapse":
                    op = CollapsePoincare3D(mesh, center=center)
                elif name == "strong":
                    op = StrongCollapsePoincare3D(mesh, center=center, threads=threads)
                else:
                    raise ValueError(name)
            self.ops[name] = op
            self.setup[name] = t.elapsed
        self._matrices = {}

    def bstar(self, k, boundary=False):
        key = (k, boundary)
        if key not in self._bstar:
            self._bstar[key] = BStarOperator(self.mesh, k, boundary=boundary)
        return self._bstar[key]

    def apply(self, name, k, u):
        if name == "bstar":
            return self.bstar(k)(u)
        return self.ops[name].apply(k, u)

    def linear_map(self, name, k):
        """(apply, apply_T) for operator ``name`` in degree k."""
        if name == "bstar":
            H = self.bstar(k)
            return H, H.transpose
        op = self.ops[name]
        if isinstance(op, CollapsePoincare3D):
            return (lambda u: op.apply(k, u)), (lambda z: op.apply_transpose(k, z))
        key = (name, k)
        if key not in self._matrices:
            self._matrices[key] = op.matrix(k)
        A = self._matrices[key]
        return (lambda u: A @ u), (lambda z: A.T @ z)

    def pi0(self, name, w0):
        """The value pi^0 w0 of the homotopy formula for operator ``name``."""
        if name == "bstar":
            from discrete_poincare.whitney3d import mass_matrix
            m = mass_matrix(self.mesh, 0) @ np.ones(self.mesh.num_vertices)
            return (m @ w0) / m.sum()
        return self.ops[name].evaluate_0form_at_a(w0)


def quiet():
    warnings.simplefilter("ignore")


# ----------------------------------------------------------------------
# Figures (matplotlib, for the paper)
# ----------------------------------------------------------------------
# Each operator keeps the same colour in every figure (validated categorical palette, fixed
# order), with a distinct marker and line style as secondary encoding for print and for
# colour-vision deficiencies.
STYLE = {  # labels in the notation of Section 8 of the paper
    "bstar":         dict(color="#2a78d6", marker="o", ls="-",  label=r"$\mathcal{H}$: reference"),
    "cone":          dict(color="#eb6834", marker="s", ls="-",  label=r"$\mathcal{P}_{\mathrm{W}}$: straight cones"),
    "collapse":      dict(color="#1baf7a", marker="^", ls="--", label=r"$P_{\mathrm{C}}$: collapse"),
    "strong":        dict(color="#e87ba4", marker="D", ls="-.", label=r"$P_{\Psi}$: strong collapse"),
    "bogovskii":     dict(color="#008300", marker="P", ls="-",  label="$\\mathcal{B}$: Bogovski\u012d"),
    "bstar-iter":    dict(color="#6250d6", marker="x", ls=":",  label=r"$\mathcal{H}$ by MINRES"),
    # the second Whitney-form-based operator shares the hue of the first (composite encoding:
    # same family, other marker and line style) instead of a ninth categorical hue
    "sweep":         dict(color="#eb6834", marker="h", ls="-.", label=r"$\mathcal{P}_\Phi$: Lipschitz contraction"),
}


def figure(nrows=1, ncols=1, width=6.4, height=2.6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
        "lines.linewidth": 1.6, "lines.markersize": 5,
    })
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.grid(True, which="major")
    return fig, axes


def plot_series(ax, x, y, name, **kw):
    st = dict(STYLE[name])
    st.update({k: v for k, v in kw.items() if v is not None})
    ax.plot(x, y, color=st["color"], marker=st["marker"], ls=st["ls"], label=st["label"],
            markerfacecolor="white" if st["marker"] not in ("x", "*", "P") else st["color"],
            markeredgewidth=1.2, markevery=st.get("markevery"))


def slope_guide(ax, x, y0, p, text):
    """Reference line y = y0 (x / x[0])^p, drawn recessively, with its slope as label."""
    x = np.asarray(x, float)
    y = y0 * (x / x[0]) ** p
    ax.plot(x, y, color="#9a9a9a", lw=0.9, ls="-", zorder=0)
    ax.annotate(text, (x[-1], y[-1]), textcoords="offset points", xytext=(3, 0),
                fontsize=7, color="#6f6f6f", va="center")


def _tick_label(v, _=None):
    """Plain decimal tick label; powers of ten >= 1e4 or <= 1e-3 as 10^k."""
    if v <= 0:
        return ""
    e = np.log10(v)
    if abs(e - round(e)) < 1e-9 and (v >= 1e4 or v <= 1e-3):
        return rf"$10^{{{int(round(e))}}}$"
    return f"{v:g}"


def plain_log_ticks(ax, axis="both"):
    """Plain decimal labels on log axes, with labelled sub-ticks when the range is short."""
    import matplotlib.ticker as mt
    fmt = mt.FuncFormatter(_tick_label)
    for name in ("x", "y") if axis == "both" else (axis,):
        a = getattr(ax, f"{name}axis")
        lo, hi = sorted(getattr(ax, f"get_{name}lim")())
        a.set_major_formatter(fmt)
        decades = np.log10(hi / lo)
        if decades < 1.5:
            if decades < 0.5:
                subs = (2, 3, 4, 5, 6, 8) if name == "x" else (2, 3, 5)
            else:
                subs = (2, 5)
            a.set_minor_locator(mt.LogLocator(base=10, subs=subs))
            a.set_minor_formatter(fmt)
        else:
            a.set_minor_formatter(mt.NullFormatter())


def h_ticks(ax, hs, min_gap=0.15):
    """Label a log mesh-size axis at the mesh sizes used (2 significant digits).

    A label closer than ``min_gap`` (as a fraction of the axis range in log scale) to
    the previous label, or to the last one, is left out so that labels do not collide;
    the first and last mesh sizes are always labelled.
    """
    import matplotlib.ticker as mt
    hs = sorted(set(float(f"{h:.2g}") for h in hs))
    if not hs:  # empty panel
        return
    logs = np.log10(hs)
    span = max(logs[-1] - logs[0], 1e-12)
    keep = [0]
    for i in range(1, len(hs) - 1):
        if (logs[i] - logs[keep[-1]]) / span >= min_gap and (logs[-1] - logs[i]) / span >= min_gap:
            keep.append(i)
    if len(hs) > 1:
        keep.append(len(hs) - 1)
    ax.xaxis.set_major_locator(mt.FixedLocator(hs))
    ax.xaxis.set_major_formatter(mt.FixedFormatter([f"{h:g}" if i in keep else ""
                                                    for i, h in enumerate(hs)]))
    ax.xaxis.set_minor_locator(mt.NullLocator())


def legend_below(fig, ax, ncol=3):
    """One shared legend under the panels (call ``save(..., legend_rows=...)`` to reserve space)."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False)
    return int(np.ceil(len(labels) / ncol))


def save(fig, out, name, legend_rows=0):
    os.makedirs(out, exist_ok=True)
    bottom = 0.0
    if legend_rows:
        bottom = (0.2 + 0.17 * legend_rows) / fig.get_figheight()
    fig.tight_layout(rect=(0, bottom, 1, 1))
    for ext in ("pdf", "png"):
        path = os.path.join(out, f"{name}.{ext}")
        fig.savefig(path, dpi=200)
    print(f"wrote {os.path.relpath(os.path.join(out, name))}.pdf/.png")
