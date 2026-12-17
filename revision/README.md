# revision/ — computations added in the revision (JASA-14830)

This folder holds the scripts and stored results behind the figures, tables, and numbers that were added in the
revised manuscript. The main benchmark (Cases 1 and 2, Figs. 3–7) is reproduced by the top-level scripts of the
repository; see the change log in the top-level `README.md` for what changed there with respect to the submitted
version (tag `v1.0-jasa-submission`).

## What was added

- **Reflector length, element count, frequency** (Secs. IV D and IV E, Table II): `40_reference_consistency`,
  `10_bem_sweeps`, `12_frequency_and_M_rule`, `26_table_values`, `41_fem_length`, `55_case2_1000Hz_check`.
- **Extended spectral support** (Sec. IV F, Table IV, Figs. 3(d) and 8): the operator is also built on the support
  |k_Gamma| <= k_max with k_max > k (`common/evanescent_extension_test.py`, `common/case2_ext.py`); Fig. 3(d) is drawn by `71_fig3_case3`.
- **Case 3** (Sec. IV G, Tables III and IV, Fig. 9): a rigid surface with periodic rectangular grooves, compared with BEM and
  FEM models in which the grooves are meshed (`common/groove_*.py`, `case3_groove_step2`, `25_fem_groove`,
  `44_fig_bem_fem_rows`, `45_local_model_groove`, `50_table_fill`).
- **Computational cost** (Sec. IV H, Table V): `43_bem_cost` (BEM), `37_ordering_cost`, `32_cost_measurement`, and
  `52_fem_reference_2p5mm` (FEM).

## Where each result comes from

`revision_manifest.csv` lists, for every item of the manuscript, the values, the folder, the scripts, the stored
outputs, and whether the result was re-run for this release.

| Manuscript item | Folder |
|---|---|
| Fig. 3(d) | `71_fig3_case3` |
| Figs. 4 and 5 | `72_fig_boundary_as_modeled` (final drawing; uses the top-level `data/` and `make_fig_composite_5x2_rev5.py`), `47_fig4_fig5_surface` |
| Fig. 6 | top level (`plot_sweep_fixed.py`, `data/*_sweep_fixed.csv`) |
| Table II, Secs. IV D and IV E | `40_reference_consistency`, `10_bem_sweeps`, `12_frequency_and_M_rule`, `26_table_values`, `41_fem_length`, `55_case2_1000Hz_check` |
| Table IV, Sec. IV F, Fig. 8 | `40_reference_consistency`, `53_order_unification`, `41_fem_length`, `72_fig_boundary_as_modeled` |
| Table III, Sec. IV G, Fig. 9 | `common`, `case3_groove_step2`, `25_fem_groove`, `45_local_model_groove`, `44_fig_bem_fem_rows`, `50_table_fill`, `72_fig_boundary_as_modeled` |
| Table V, Sec. IV H | `43_bem_cost`, `37_ordering_cost`, `32_cost_measurement`, `52_fem_reference_2p5mm` |

## Notes on the stored results

- **Mode-matching truncation.** The manuscript uses |n| <= 8 in all computations. Some stored tables of this folder
  were computed earlier with |n| <= 6 (`40_reference_consistency`, `26_table_values`, `42_fig_case2_L16`). They were
  recomputed with |n| <= 8 in `53_order_unification` (88 values; the largest change is 0.057 percentage point, and no
  value quoted in the manuscript changes at the quoted precision). Where both exist, `53_order_unification` holds the
  values of the manuscript.
- **Two references for Case 2.** `40_reference_consistency/reference_B.py` computes the reference for the infinite
  periodic surface (the same computation as the top-level `reference_solver_v2.py`). The "windowed" reference, in
  which the incident boundary pressure is restricted to the reflector aperture, is used only for the corresponding
  columns of Table II (`common/case2_ext.py`, `26_table_values`).
- **`10_bem_sweeps/L_and_mesh_sweeps.csv`.** Only the Case 1 columns are used in the manuscript (2.58% -> 2.46%). The
  Case 2 columns of this file refer to earlier references and are superseded by `53_order_unification`.
- **Figures 4, 5, 8, and 9.** The versions in the manuscript are those of `72_fig_boundary_as_modeled`: the strip at
  the bottom of each panel shows the boundary as it is modeled in that panel (black: rigid portions; gray: flat
  boundary carrying the operator). The fields and the errors are those of the earlier drawings
  (`47_fig4_fig5_surface`, `44_fig_bem_fem_rows`), which the script reuses.
- **Timings** were measured on a workstation (Intel Xeon W-2133, 32 GB); see the `environment*.txt` files.

## Running the scripts

Python 3 with NumPy, SciPy, and Matplotlib (see `requirements.txt` at the top level). The scripts import the modules
in `revision/common` through a relative path and expect the folder layout of this directory. The script that draws
Figs. 4, 5, 8, and 9 from the stored fields takes the path of the repository as an optional argument, e.g.

    python revision/72_fig_boundary_as_modeled/make_figs_boundary_as_modeled.py .

The FEM runs at 16 m (`41_fem_length`) need up to 27 GB of memory at an element size of 4 mm, and the 2.5-mm FEM
reference (`52_fem_reference_2p5mm`) needs about 18 GB; their observation-point fields are stored, so the errors and
figures can be reproduced without repeating them.

Comments in the scripts of this folder are partly in Japanese.
