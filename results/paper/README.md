# Data of the paper

This folder holds the data of the numerical experiments in Section 8 of the paper, and the
figures drawn from them. The scripts in `experiments/` write files of the same form.

| file | script | in the paper |
|---|---|---|
| `e1_identities.csv` | `e1_identities.py` | Section 8.2 (residuals of the homotopy formulas) |
| `e2_operator_norms.csv`, `e2_operator_norms.pdf` | `e2_operator_norms.py` | Figure 7 |
| `e3_runtime.csv`, `e3_runtime_k2.pdf` | `e3_runtime.py` | Figure 10 |
| `e4_non_star_shaped.csv`, `e4_non_star_shaped.pdf` | `e4_non_star_shaped.py` | Figure 8 |
| `e5_bogovskii.csv`, `e5_bogovskii.pdf` | `e5_bogovskii.py` | Figure 9 |
| `e6_team7.csv`, `e6_team7_A1B1.csv`, `e6_team7_A1B1.pdf` | `e6_team7.py` | Table 1 (the times) |
| `meshes_cube_slot.pdf`, `mesh_team7.pdf` | `plot_meshes.py` | Figures 6 and 11 |

The figures of experiments E2 to E6 (also that of E6, which the paper does not show) are
drawn from the CSV files, without recomputing anything, by

```bash
python experiments/run_all.py --replot --out results/paper
```

## Columns

Operators are named as follows (column `operator` or `method`, or the column names of
`e6_team7_A1B1.csv`):

| name | operator in the paper |
|---|---|
| `bstar` | ℋ, the potential of smallest L² norm (global solve of (8.1)); ℋ₀ in E5 |
| `cone` | 𝒫_W, straight cones |
| `sweep` | 𝒫_Φ, Lipschitz contraction |
| `collapse` | P_C, collapse (from the outside in) |
| `strong` | P_Ψ, strong collapse |
| `bogovskii` | 𝔅, discrete Bogovskiĭ operator |
| `T_h` | the interpolated current vector potential of TEAM problem 7 |

`nt` is the number of tetrahedra and `h` the maximal edge length. Norms are L² norms (`norm_exact`,
`norm_exact_k2`, `norm_exact_k3`: operator norms on exact forms). Times (`setup`, `apply`,
`total`, `seconds`, `apply_time`, `time_*`) are in seconds. In `e6_team7.csv`, `norm_ratio_box`
and `norm_ratio_plate` are norms relative to ℋJ_h over the air box and over the plate, and
`rel_L2_diff_biot_savart_gap` is the relative L² difference from the Biot–Savart field over the
air gap. `e6_team7_A1B1.csv` holds the z-component of μ₀H_s in mT along the line A1–B1 on the
finest mesh.

## Notes

The timings that the paper reports (E3 and E6) depend on the machine and on the sparse direct
solver. E1 and E4 were run on another machine than E2, E3, E5 and E6; the paper uses the residuals
and norms of E1 and E4, but not their timings.
