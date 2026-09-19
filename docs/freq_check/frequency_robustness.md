# Frequency-robustness check (supplementary; not part of the paper)

Supplementary verification accompanying the JASA manuscript: the frequency is
varied while **everything else is held fixed** — geometry (L = 4 m, T = 0.2 m,
a = 0.5), spectral bin count (M = 200), BEM discretization (N_b = 120), FEM
mesh/PML (tuned at 1500 Hz, N_b = 801). Mode-matching truncation is raised
with frequency (|n| <= 3 at 2000 Hz, |n| <= 4 at 3000 Hz).

![Relative L2 errors vs frequency](freq_robustness.png)

## Results (complex L2 error / amplitude-only error, %)

| f [Hz] | 2L/λ | BEM Case 1 | BEM Case 2 | FEM Case 1 | FEM Case 2 |
|---:|---:|---:|---:|---:|---:|
| 500  | 11.6 | 4.29 / 2.98 | 2.48 / 1.74 | 8.26 / 5.78 | 4.16 / 2.76 |
| 1500 (paper) | 34.9 | 2.58 / 1.83 | 2.32 / 1.64 | 5.99 / 3.19 | 6.20 / 2.58 |
| 2000 | 46.6 | 2.47 / 1.75 | 3.84 / 2.71 | 8.97 / 3.13 | 9.24 / 3.33 |
| 3000 | 69.9 | 2.46 / 1.72 | 2.95 / 2.10 | 23.46 / 4.92 | 22.23 / 4.59 |

Raw numbers with per-run metadata: [`freq_check_results.csv`](freq_check_results.csv).

## Interpretation

- **The specular (trivial-operator) and scattering errors remain comparable in
  both solvers at every frequency** — the floor is set by the solver
  configuration, and the operator embedding adds no error above it, even in
  the degraded FEM regime at 3000 Hz (23.5 % vs 22.2 %).
- **The amplitude-only error stays at 2–6 % everywhere**, including FEM at
  3000 Hz (≈5 %): the mesh (~20 elements per wavelength at 3000 Hz) resolves
  the field amplitudes at all frequencies. The growth of the complex-field
  error (6 % → 9 % → 23 % for FEM at 1500 → 2000 → 3000 Hz) is therefore
  **accumulated phase (dispersion/pollution) error** of the P1 elements,
  which scales roughly as k³h², plus the fixed PML tuning — i.e., the
  effective upper frequency limit of the 1500-Hz-tuned FEM setup for
  complex-field accuracy lies between 2000 and 3000 Hz, while the mesh
  spacing itself remains adequate.
- **BEM stays at 2.5–4.3 % across the full 6x range**, down to 3.4 elements
  per wavelength at 3000 Hz and through the classical resolution limit
  (5.2 elements per wavelength at 2000 Hz).
- **The low-frequency increase (Case 1 in both solvers)** is consistent with
  the finite-length effect: both references assume an infinitely extended
  boundary, while the solvers model a finite reflector of length L.

## Sound-pressure fields

Reference vs. operator-embedded fields and their difference at each frequency.
At all frequencies the operator solution is visually indistinguishable from
the mode-matching reference in |p|; the FEM difference at 3000 Hz shows the
fringe pattern of displaced standing-wave nodes — the signature of phase
error, not of amplitude error. For Case 1 the residual concentrates toward
the reflector edges, consistent with the finite-length effect discussed in
the paper.

![BEM Case 1 fields](freq_fields_bem_case1.png)

![BEM Case 2 fields](freq_fields_bem_case2.png)

![FEM Case 1 fields](freq_fields_fem_case1.png)

![FEM Case 2 fields](freq_fields_fem_case2.png)

## Reproduction

```bash
# BEM (fast; runs anywhere); saves fields to fields/
python3 freq_check_fields.py 500 2 2
python3 freq_check_fields.py 1500 2 2   # baseline reproduction (2.58 / 2.32 %)
python3 freq_check_fields.py 2000 3 3
python3 freq_check_fields.py 3000 4 4

# FEM (requires the mesh; ~15-20 min per frequency); saves fields to fields/
python3 freq_check_fem_fields.py 500 2 2
python3 freq_check_fem_fields.py 1500 2 2   # baseline reproduction (5.99 / 6.20 %)
python3 freq_check_fem_fields.py 2000 3 3
python3 freq_check_fem_fields.py 3000 4 4
```

The BEM runs were executed in a clean Linux environment and the FEM runs on
the authors' machine; both reproduce the paper's baseline values exactly
before the frequency is varied.
