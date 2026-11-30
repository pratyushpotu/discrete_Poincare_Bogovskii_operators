# Discrete Poincaré and Bogovskiĭ operators

This repository contains the Python code for the paper

> J. Guzmán, A. N. Hirani, B. Liu and P. Potu,
> *Discrete Poincaré and Bogovskiĭ operators on cochains and Whitney forms*,
> [arXiv:2603.29018](https://arxiv.org/abs/2603.29018).

It implements the discrete Poincaré operators and the discrete Bogovskiĭ operator of the paper for
lowest-order Whitney forms on tetrahedral meshes, and it reproduces every table and figure of the
numerical experiments in Section 8.

A discrete Poincaré operator P maps a k-cochain u to a (k−1)-cochain and satisfies the homotopy
formula dP + Pd = id − π, where π is zero for k ≥ 1 and the evaluation at a point for k = 0. So if
u is exact, then Pu is a potential of u: d(Pu) = u.

## Operators

| paper | class | module | definition in the paper | applies to |
|---|---|---|---|---|
| 𝒫_W, straight cones | `ConePoincare3D` | `geometric3d` | Definitions 3.6 and 4.7 | domains star-shaped with respect to a |
| 𝒫_Φ, Lipschitz contraction | `SweepPoincare3D` | `geometric3d` | Definition 5.9, with the contraction Φ of Section 8.1 | domains that this Φ contracts, such as the slot domain |
| P_C, collapse | `CollapsePoincare3D` | `collapse3d` | Definitions 3.4 and 4.3 | collapsible meshes |
| P_Ψ, strong collapse | `StrongCollapsePoincare3D` | `strong3d` | Definitions 3.4, 5.6 and 6.7 | strongly collapsible meshes, such as Kuhn meshes |
| 𝔅, Bogovskiĭ | `ConeBogovskii3D` | `geometric3d` | (7.6), Theorems 7.8 and 7.11 | forms with vanishing traces, star-shaped domains |
| ℋ, smallest L² norm | `BStarOperator` | `baselines3d` | (8.1) | any mesh of a contractible domain (global solve) |

Each operator has `apply(k, u)`; `BStarOperator(mesh, k)` is called directly on u. The Whitney form
based operators compute the integrals over cones exactly, by clipping them against the tetrahedra
they meet, in O(N^{4/3}) operations on a mesh with N tetrahedra. The combinatorial operators P_C
and P_Ψ are applied by back substitution in O(N) operations.

The greedy collapse can get stuck, also on meshes of contractible domains, and
`CollapsePoincare3D` then raises an error. The greedy collapse succeeds on all meshes of the
experiments; the paper mentions, as future work, how potentials could still be computed when it
gets stuck (Section 8.6).

The other modules are:

* `mesh3d`: tetrahedral meshes (`TetMesh`), orientations, incidence matrices, and Kuhn and Gmsh
  mesh generators;
* `whitney3d`: lowest-order Whitney forms: mass matrices, de Rham maps and evaluation;
* `norms3d`: L² operator norms on all forms or on exact forms (`operator_norm`, Lanczos);
* `team7`: TEAM Workshop Problem 7: the mesh, the current density of the coil and its
  Biot–Savart field.

## Installation

```bash
git clone https://github.com/pratyushpotu/discrete_Poincare_Bogovskii_operators.git
cd discrete_Poincare_Bogovskii_operators
pip install -e ".[test]"        # or: pip install -r requirements.txt
pip install pypardiso           # optional (x86 only): faster global solves on large meshes
pip install pyamg               # optional: the iterative solver for ℋ (--iterative in E3, E6)
```

The code needs Python 3.9 or later with NumPy, SciPy, Numba, Gmsh, meshio and Matplotlib; PyAMG
is needed only for the iterative solver for ℋ, which the experiments of the paper do not use.
It was tested on Linux with Python 3.13, NumPy 2.5, SciPy 1.18, Numba 0.68 and Gmsh 4.15. The first
use of an operator compiles its Numba kernels, which are then cached.

## Quick start

```python
import numpy as np
from discrete_poincare import (kuhn_cube_mesh, generic_point, BStarOperator, CollapsePoincare3D,
                               ConePoincare3D)
from discrete_poincare.whitney3d import mass_matrix

mesh = kuhn_cube_mesh(8)                  # Kuhn mesh of the unit cube (3072 tetrahedra)
d0, d1, d2 = mesh.incidence()             # coboundary matrices on 0-, 1- and 2-cochains
u = d1 @ np.random.default_rng(0).standard_normal(mesh.num_edges)   # an exact 2-cochain

potentials = {
    "P_C (collapse)":         CollapsePoincare3D(mesh).apply(2, u),
    "P_W (straight cones)":   ConePoincare3D(mesh, generic_point(mesh, [0.5, 0.5, 0.5])).apply(2, u),
    "H (smallest L2 norm)":   BStarOperator(mesh, 2)(u),
}
M1 = mass_matrix(mesh, 1)                 # L2 inner product of Whitney 1-forms
for name, v in potentials.items():
    print(f"{name:22s} max|dv - u| = {np.abs(d1 @ v - u).max():.1e}   ||v|| = {np.sqrt(v @ M1 @ v):.4f}")
```

All three are potentials of u, and ℋ gives the one of smallest norm:

```
P_C (collapse)         max|dv - u| = 4.4e-15   ||v|| = 31.6189
P_W (straight cones)   max|dv - u| = 2.1e-14   ||v|| = 20.9018
H (smallest L2 norm)   max|dv - u| = 2.3e-14   ||v|| = 9.7819
```

## Reproducing the experiments of the paper

| script | paper | content |
|---|---|---|
| `e1_identities.py` | Section 8.2 | residuals of the homotopy formulas for all operators, on meshes of the cube and of the slot domain |
| `e2_operator_norms.py` | Figure 7 | norms on exact 2- and 3-forms under mesh refinement |
| `e3_runtime.py` | Figure 10 | time for one potential and norms relative to ℋ |
| `e4_non_star_shaped.py` | Figure 8 | the slot domain: 𝒫_Φ, P_C and P_Ψ apply, 𝒫_W does not |
| `e5_bogovskii.py` | Figure 9 | norms of 𝔅 and of ℋ₀ on forms with vanishing traces |
| `e6_team7.py` | Table 1 | source fields for TEAM problem 7: times (prints the rows of Table 1), and a comparison with the Biot–Savart field |
| `plot_meshes.py` | Figures 6 and 11 | pictures of the meshes |

```bash
python experiments/run_all.py --quick --out results/quick    # all of them on small meshes
python experiments/run_all.py --out results/run              # on the meshes of the paper
python experiments/compare_with_paper.py results/run         # compare with the data of the paper
python experiments/run_all.py --replot --out results/paper   # redraw the figures of the paper
python experiments/e2_operator_norms.py --hs 0.35,0.25 --ns 4,6   # one script, chosen meshes
```

The scripts write CSV files and figures (PDF and PNG) to `results/`, or to the folder given by
`--out`. `--replot` redraws the figures of a script from the CSV files in `--out` without
recomputing them. Every script has `--help`. The main options are:

* `--hs`, `--ns`: comma-separated mesh sizes of the unstructured meshes and numbers of
  subdivisions of the Kuhn meshes (E2 to E4);
* `--threads`: number of threads (default: all cores);
* `--k3` (E3): also k = 3; `--iterative` (E3, E6): also ℋ computed with MINRES;
* `--levels` (E6): number of TEAM 7 meshes (the paper uses four);
* `--append` (E4): add rows to an existing CSV file, to split a long run.

### Running all experiments

`run_all.py` runs each experiment as a separate process, so that a failure, for example for lack
of memory, does not stop the others; it lists the failures at the end, and `--only e2,e4` (or
`--skip e3`) reruns some of them. It writes `machine.txt` to the output folder: the processor, the
memory, the versions of the libraries, the sparse direct solver and the time of each experiment.
`compare_with_paper.py` compares a run with the data of the paper: the meshes, the norms
(Figures 7 to 9), the times (Figure 10 and Table 1) and the homotopy residuals (Section 8.2).
The norms do not depend on the machine, but the unstructured meshes depend on the Gmsh version,
and on a slightly different mesh the norms of the combinatorial operators can differ by up to
about 10% on the coarsest meshes, because the greedy collapse changes with the mesh.

With `--quick`, all experiments together take a few minutes on a laptop. The full run can take
hours, and the largest meshes need a workstation: the direct solve for ℋ on each of the two
largest meshes of E3, with about 8·10⁵ tetrahedra, needs about 15 GB of memory, more than a
machine with 16 GB has free. On such a machine, leave them out:

```bash
python experiments/e3_runtime.py --hs 0.1,0.07,0.05,0.035,0.025 --ns 10,16,24,32,40
python experiments/run_all.py --skip e3
```

E4 on its finest Kuhn mesh needs more than 7 GB. Only E3 (Figure 10) and E6 (Table 1) report
times in the paper. Timings depend on the machine and on the sparse direct solver; PARDISO
(through `pypardiso`) is considerably faster than SciPy's SuperLU on the larger meshes. Gmsh
versions can give slightly different unstructured meshes.

E2 reports k = 2 and 3. On exact 1-forms every operator gives P dw = w − π w, so the norms for
k = 1 only measure the point evaluation π (`--with-k1` reports them anyway). The homotopy residuals
of 𝒫_Φ on unstructured meshes are larger than those of the other operators (up to about 10⁻⁷),
because parts of its chains lie in boundary planes, where the clipping is ill-conditioned.

### Data of the paper

`results/paper` holds the data of all tables and figures of Section 8 as CSV files, together with
the figures; see [`results/paper/README.md`](results/paper/README.md).

## Tests

```bash
pytest
```

The tests take about a minute. They check the homotopy formulas of all operators, the complex
property PP = 0, transposes and explicit matrices against `apply`, the minimality of ℋ, the
Whitney forms, the vanishing traces of 𝔅, and the TEAM 7 source. One test compares PARDISO with
SuperLU and is skipped if PARDISO is not installed.

## Repository layout

```
src/discrete_poincare/   the package
experiments/             the experiments of Section 8 (E1 to E6), the mesh figures, run_all.py,
                         compare_with_paper.py
results/paper/           the data and figures of Section 8
tests/                   tests (pytest)
```

## Citing

If you use this code, please cite the paper, and if appropriate the code:

```bibtex
@misc{GuzmanHiraniLiuPotu2026,
  author        = {Guzm\'an, Johnny and Hirani, Anil N. and Liu, Bingyan and Potu, Pratyush},
  title         = {Discrete {P}oincar\'e and {B}ogovski\u{\i} operators on cochains and {W}hitney forms},
  year          = {2026},
  eprint        = {2603.29018},
  archivePrefix = {arXiv},
  primaryClass  = {math.NA},
}

@misc{GuzmanHiraniLiuPotuCode,
  author       = {Guzm\'an, Johnny and Hirani, Anil N. and Liu, Bingyan and Potu, Pratyush},
  title        = {Python code for ``{D}iscrete {P}oincar\'e and {B}ogovski\u{\i} operators on cochains and {W}hitney forms''},
  howpublished = {\url{https://github.com/pratyushpotu/discrete_Poincare_Bogovskii_operators}},
  year         = {2026},
}
```

GitHub also offers these through "Cite this repository" (`CITATION.cff`).

## License

The code is released under the MIT License; see [`LICENSE`](LICENSE).
