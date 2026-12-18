# revision/ — computations added in the revision (JASA-14830)

This folder holds the scripts and stored results behind the figures, tables, and numbers that were added in the
revised manuscript. The main benchmark (Cases 1 and 2, Figs. 3–7) is reproduced by the top-level scripts of the
repository; see the change log in the top-level `README.md` for what changed there with respect to the submitted
version (tag `v1.0-jasa-submission`).

## Layout

The folders follow the sections, figures, and tables of the manuscript.

| Folder | Contents |
|---|---|
| `common/` | Shared modules (problem setup, mode matching, operator on the extended support, BEM and FEM routines for Case 3) |
| `figures/` | Drawings of Figs. 3(d), 4, 5, 8, and 9 and the fields they use |
| `figures/fig3d_case3/` | Fig. 3(d) |
| `figures/figs4_5_8_9_final/` | Final drawings of Figs. 4, 5, 8, and 9 (the versions in the manuscript) |
| `figures/figs4_5_fields/` | Case 2 reference for Fig. 5 and the earlier drawing script of Figs. 4 and 5, reused by the final drawing |
| `figures/figs8_9_fields/` | BEM fields of Fig. 9, errors of Figs. 8 and 9, and the drawing routines reused by the final drawing |
| `figures/fig8_bem_fields_order8/` | BEM fields of Fig. 8 (truncation order 8) |
| `order8_recomputation/` | Sec. IV B: recomputation of the values with the mode-matching truncation \|n\| <= 8 |
| `sec4D_frequency_and_bin_count/` | Sec. IV D: threshold on the spectral bin count at other lengths and frequencies |
| `sec4E_table2_reflector_length/` | Table II and Sec. IV E: reflector length, element count and size, frequency |
| `sec4E_table2_reflector_length/bem_reflector_length/` | BEM against the infinite reference (`reference_B.py`); also the setting check of Table IV and the source-height check of Sec. IV F (`run_setting_check.py`) |
| `sec4E_table2_reflector_length/windowed_reference/` | Windowed-reference columns of Table II |
| `sec4E_table2_reflector_length/bem_element_count/` | BEM element count (Case 1) |
| `sec4E_table2_reflector_length/fem_reflector_length/` | FEM at L = 16 m, element sizes 6.25, 5, and 4 mm (also used by Fig. 8) |
| `sec4E_table2_reflector_length/case2_1000Hz/` | Case 2 at 1000 Hz, L = 4 m |
| `sec4F_table4_spectral_support/` | Table IV and Sec. IV F: invertibility of I + C_r, reference order for the source-height check |
| `sec4G_table3_case3/` | Table III and Sec. IV G: Case 3 (periodic grooves), BEM and FEM, locally reacting model, remaining entries of Table III |
| `sec4H_table5_cost/` | Table V and Sec. IV H: computational cost (`bem_cost`, `fem_ordering_cost`, `fem_cost_measurement`, `fem_reference_2p5mm`) |

A script that serves several items is kept in the folder of its main item; `revision_manifest.csv` and the table
below refer to it from the other items.

## Where each result comes from

`revision_manifest.csv` lists, for every item of the manuscript, the values, the folder, the scripts, the stored
outputs, and whether the result was re-run for this release. Folders below are relative to `revision/`.

| Manuscript item | Folder |
|---|---|
| Fig. 3(d) | `figures/fig3d_case3` |
| Figs. 4 and 5 | `figures/figs4_5_8_9_final` (final drawing; uses the top-level `data/` and `make_fig_composite_5x2_rev5.py`), `figures/figs4_5_fields` |
| Fig. 6 | top level (`plot_sweep_fixed.py`, `data/*_sweep_fixed.csv`) |
| Fig. 8 | `figures/figs4_5_8_9_final` (final drawing), `figures/fig8_bem_fields_order8` (BEM), `sec4E_table2_reflector_length/fem_reflector_length` (FEM), `figures/figs8_9_fields` |
| Fig. 9 | `figures/figs4_5_8_9_final` (final drawing), `figures/figs8_9_fields` (BEM), `sec4G_table3_case3` (FEM, locally reacting model) |
| Table II, Sec. IV E | `sec4E_table2_reflector_length` |
| Table III, Sec. IV G | `sec4G_table3_case3`, `common` |
| Table IV, Sec. IV F | `sec4E_table2_reflector_length/bem_reflector_length` (`run_setting_check.py`), `sec4F_table4_spectral_support` |
| Table V, Sec. IV H | `sec4H_table5_cost`, `sec4G_table3_case3` (FEM fields at 5 mm) |
| Sec. IV B (truncation \|n\| <= 8) | `order8_recomputation` |
| Sec. IV D | `sec4D_frequency_and_bin_count` |

## Notes on the stored results

- **Mode-matching truncation.** The manuscript uses |n| <= 8 in all computations. Some stored tables of this folder
  were computed earlier with |n| <= 6 (`sec4E_table2_reflector_length/bem_reflector_length`,
  `sec4E_table2_reflector_length/windowed_reference`). They were recomputed with |n| <= 8 in `order8_recomputation`
  (88 values; the largest change is 0.057 percentage point, and no value quoted in the manuscript changes at the
  quoted precision). Where both exist, `order8_recomputation` holds the values of the manuscript.
- **Two references for Case 2.** `sec4E_table2_reflector_length/bem_reflector_length/reference_B.py` computes the
  reference for the infinite periodic surface (the same computation as the top-level `reference_solver_v2.py`). The
  "windowed" reference, in which the incident boundary pressure is restricted to the reflector aperture, is used only
  for the corresponding columns of Table II (`common/case2_ext.py`, `sec4E_table2_reflector_length/windowed_reference`).
- **`sec4E_table2_reflector_length/bem_element_count/L_and_mesh_sweeps.csv`.** Only the Case 1 columns are used in
  the manuscript (2.58% -> 2.46%). The Case 2 columns of this file refer to earlier references and are superseded by
  `order8_recomputation`.
- **Figures 4, 5, 8, and 9.** The versions in the manuscript are those of `figures/figs4_5_8_9_final`: the strip at
  the bottom of each panel shows the boundary as it is modeled in that panel (black: rigid portions; gray: flat
  boundary carrying the operator). The fields and the errors are those of the earlier drawing scripts
  (`figures/figs4_5_fields`, `figures/figs8_9_fields`), which the script reuses. The earlier drawings themselves and
  the order-6 version of the Fig. 8 BEM fields were removed in the reorganization of this folder (2026-12-18).
- **Earlier reference for Case 2.** `sec4E_table2_reflector_length/bem_reflector_length/ref_case2_infinite.npy` is the
  reference used before the reference of the manuscript (`ref_case2_infinite_B.npy`, identical to the top-level
  `data/ref_case2.npy`) was adopted. `run_refB_all.py` and `run_L_and_mesh_sweeps.py` read it to report the errors
  against both references; the manuscript quotes the values against the latter. `run_L_and_mesh_sweeps.py` also reads
  `bem_element_count/ref_case2_submitted_v1.0.npy`, the windowed reference of the submitted version (`data/ref_case2.npy`
  at the tag `v1.0-jasa-submission`). `run_refB_all.py` reads the FEM fields of an earlier bin-count sweep
  (`bem_reflector_length/fem_M_sweep_fields_earlier`); its rows "published field" use the current `data/fields`
  (truncation |n| <= 8). The FEM fields
  `sec4D_frequency_and_bin_count/fem_fields_h*.npz` are the stored inputs of `run_refB_extra.py`.
- **Timings** were measured on a workstation (Intel Xeon W-2133, 32 GB); see the `environment*.txt` files.
  `sec4H_table5_cost/fem_ordering_cost/run_ordering_cost.py` is included for reference only: it imports modules
  that are not part of this repository and does not run from this repository alone. Its measured timings are stored
  (`ordering_cost.csv`, `ordering_median_3runs.csv`).

## Running the scripts

Python 3 with NumPy, SciPy, and Matplotlib (see `requirements.txt` at the top level). The scripts import the modules
in `revision/common` (and, where needed, `reference_B.py`) through relative paths and expect the folder layout of
this directory. The script that draws Figs. 4, 5, 8, and 9 from the stored fields takes the path of the repository
as an optional argument, e.g.

    python revision/figures/figs4_5_8_9_final/make_figs_boundary_as_modeled.py .

The FEM runs at 16 m (`sec4E_table2_reflector_length/fem_reflector_length`) need up to 27 GB of memory at an element
size of 4 mm, and the 2.5-mm FEM reference (`sec4H_table5_cost/fem_reference_2p5mm`) needs about 18 GB; their
observation-point fields are stored, so the errors and figures can be reproduced without repeating them.

Comments in the scripts of this folder are partly in Japanese.
