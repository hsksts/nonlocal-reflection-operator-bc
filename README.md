# Nonlocal Acoustic Boundary Conditions Derived from Wavenumber-Domain Reflection Operators

Companion code for the manuscript:

> S. Hoshika, T. Iwami, N. Inoue, and A. Omoto,
> "Nonlocal Acoustic Boundary Conditions Derived from Wavenumber-Domain Reflection Operators,"
> submitted to *The Journal of the Acoustical Society of America* (2026).

This repository reproduces all numerical results of the paper: the construction of the
wavenumber-domain reflection operator **C**r, its transformation into a nonlocal
admittance boundary operator **B**Γ, the embedding of **B**Γ into 2D BEM and FEM solvers,
and the benchmark comparisons against semi-analytical mode-matching references.

*Note: source-code comments are partly in Japanese (working language of the authors).
The numerical content is fully documented in the paper.*

## Method overview

```
 mode matching / measurement          Cayley-type transform            weak-form assembly
        (offline)                 B = -diag(k⊥/k)(Cr-I)(I+Cr)^+       (BEM single-layer /
  Cr  ──────────────────────▶  B  ──────────────────────────────▶  BΓ   FEM boundary integral)
        prescribed                 spectral admittance                 BΓ = FΓ† B FΓ  (quadrature
    reflection operator                                                 synthesis, no inversion
                                                                        of FΓ)
```

Distinct boundary behaviors are compared on a **single analysis mesh** by replacing
only the boundary operator — no remeshing of the reflector.

## Repository layout

| File | Role | Paper |
|---|---|---|
| `sim_config.py` | Central configuration (frequency, geometry, grids, PML) | Table I |
| `mode_matching_utils.py` | Shared mode-matching routines | Sec. IV A |
| `cr_builder_v2.py` | Builds **C**r (Case 1: identity, Case 2: periodic slit via mode matching; nearest-bin Floquet assignment) | Fig. 3 |
| `reference_solver_v2.py` | Reference fields (Case 1: image source; Case 2: mode matching + angular-spectrum synthesis) | Sec. IV A |
| `bem_solver_v2_single_fixed.py` | 2D BEM with nonlocal operator **B**Γ | Figs. 4–5 |
| `fem_solver_v2_single_fixed.py` | 2D FEM (PML) with nonlocal operator **B**Γ | Figs. 4–5 |
| `bem_solver_local_v3.py`, `fem_solver_local_v3.py`, `local_impedance.py` | Locally reacting baseline (γ = 0 / 1 alternating) | Sec. IV E |
| `bem_solver_v2_sweep_fixed.py`, `fem_solver_v2_sweep_fixed.py`, `plot_sweep_fixed.py` | Convergence sweep over spectral bin count *M* | Fig. 6 |
| `plot_singular_values_v2.py` | Singular values of the boundary-wave transform **F**Γ | Fig. 7 |
| `make_fig_composite_5x2_rev5.py`, `make_fig_aux_v2.py`, `plot_utils.py` | Publication figure generation | Figs. 3–7 |
| `create_mesh_fine.py` | FEM mesh generation (requires [Gmsh](https://gmsh.info)) | Sec. IV B |
| `freq_check.py`, `freq_check_fem.py` | Frequency-robustness checks at 500 / 3000 Hz (BEM / FEM) | Sec. IV (limitations) |
| `run_fem_official.sh` | One-shot FEM reproduction (single case → local baseline → *M* sweep → figures) | Figs. 4–6 |
| `evanescent_check.py`, `triangle_check_fem.py` | Branch-selectable mode matching and the mode-matching / local / proposed consistency check | Sec. IV E, `docs/branch_fix/` |
| `data/` | Published operators, references, fields and sweep tables (see below) | Figs. 4–6 |

## Reproduction workflow

1. **Configure** — review `sim_config.py` (defaults reproduce the paper: f = 1500 Hz,
   L = 4 m, T = 0.2 m, a = 0.5, N_b = 120 (BEM), M = 200).
2. **Mesh (FEM only)** — `python create_mesh_fine.py` regenerates
   `rectangle2_pml3_fine_reordered.msh` (~150 MB; not tracked in git — exceeds
   GitHub's file-size limit). Requires the Gmsh executable on `PATH`.
3. **Reflection operators** — `python cr_builder_v2.py` → `Cr_case{1,2}_M*.npy`.
4. **References** — `python reference_solver_v2.py` → `ref_case{1,2}.npy`.
5. **Solvers** — `python bem_solver_v2_single_fixed.py` and
   `python fem_solver_v2_single_fixed.py` → fields and relative L² errors
   (expected: 2.6 % / 6.0 % specular, 2.3 % / 6.1 % slit scattering).
6. **Baseline** — `python bem_solver_local_v3.py`, `python fem_solver_local_v3.py`
   (expected for the slit case: 5.3 % BEM, 7.1 % FEM).
7. **Convergence and rank** — the `*_sweep_fixed.py` scripts and
   `plot_singular_values_v2.py`.
8. **Figures** — `make_fig_composite_5x2_rev5.py`, `make_fig_aux_v2.py`,
   `plot_sweep_fixed.py`.
9. **Robustness checks** — `python freq_check.py 500 2 2`,
   `python freq_check.py 3000 4 4` (BEM), and the same arguments with
   `freq_check_fem.py` (FEM). Results and discussion:
   [`docs/freq_check/frequency_robustness.md`](docs/freq_check/frequency_robustness.md).

Outputs are written to `results/` (git-ignored). For the FEM part, `bash run_fem_official.sh`
runs steps 5–8 in one go (about 3 h on a laptop; the *M* sweep dominates).

## Published data (`data/`)

Small, directly usable copies of the quantities behind Figs. 4–6, so that the
paper's numbers can be checked without rerunning the solvers:

| File | Content |
|---|---|
| `Cr_case{1,2}_M200.npy` | Reflection operators **C**r (200 × 200, complex) |
| `ref_case{1,2}.npy` | Mode-matching reference fields on the 81 × 175 observation grid |
| `fields/{bem,fem}_case{1,2}_M200_pobs.npy` | Proposed-method fields (BEM / FEM) |
| `fields/{bem,fem}_loc_case{1,2}_pobs.npy` | Locally reacting baseline fields |
| `{bem,fem}_sweep_fixed.csv` | Relative L² error vs. *M* (complex and magnitude) |

`np.linalg.norm(p - ref) / np.linalg.norm(ref)` on these arrays reproduces the
percentages quoted in the paper.

## Change log

- **2026-09** — evanescent branch of the mode-matching model corrected
  (`mode_matching_utils.ky_complex`, decaying branch +iκ). All operators,
  references and results regenerated; see
  [`docs/branch_fix/branch_fix.md`](docs/branch_fix/branch_fix.md).

## Requirements

Python ≥ 3.9 with `numpy`, `scipy`, `matplotlib`, `meshio` (see
`requirements.txt`), plus the Gmsh executable for mesh generation only.

## License

MIT — see `LICENSE`.

## Citation

Please cite the paper above (BibTeX will be added upon publication).
Correspondence: Satoshi Hoshika.
