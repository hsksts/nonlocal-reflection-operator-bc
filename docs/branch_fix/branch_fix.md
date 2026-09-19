# Evanescent-branch correction of the mode-matching model (2026-09)

## What was wrong

`mode_matching_utils.ky_complex` returned the evanescent normal wavenumber as
`k_⊥ = −i·sqrt(k_Γ² − k²)` for |k_Γ| > k. With the time convention e^{−iωt} and
reflected modes written as e^{+i k_⊥ y}, this is the *growing* branch; the
physical (decaying) branch is `k_⊥ = +i·sqrt(k_Γ² − k²)`, which is what the
paper's equations state. The evanescent Floquet orders are never synthesized
into the reference field, but they enter the mode-matching linear system through
the diagonal terms i(kγ ± κ), so the sign changes the *propagating* reflection
coefficients as well (largest effect at the shallow evanescent orders n = ±1 at
T/λ ≈ 0.87; ΔR up to 0.45 near normal incidence for n = 0).

## How the correct branch was established

The same fixed-admittance slit boundary (γ = 0 on the rigid parts, γ = 1 on the
open parts) was solved by a locally reacting BEM that uses the free-space Green's
function and therefore involves no branch choice. Against this independent
solution:

| reference (mode matching) | rel. L² error of local BEM |
|---|---|
| legacy branch, propagating orders only | 16.0 % (15.6 % even in the far band) |
| decay branch, all orders (evanescent included) | 3.0 %, flat over distance |
| decay branch, propagating orders only | 3.7 % (13.7 % only within λ/4 of the boundary) |

The decay branch is the physical one; the residual with the propagating-only
reference is the textbook signature of the omitted evanescent near field.
(`branch_arbitration_f1500.png`, `verification_triangle_f1500.png`,
`verification_triangle_fem_f1500.png`.)

## Effect on the paper's numbers

The proposed pipeline is self-consistent (C_r and the reference share the same
mode-matching model), so its errors are practically unchanged:

| quantity (1500 Hz, M = 200) | legacy | corrected |
|---|---|---|
| proposed BEM, Case 1 / Case 2 | 2.58 / 2.32 % | 2.58 / 2.30 % |
| proposed FEM, Case 1 / Case 2 | 5.98 / 6.20 % | 5.99 / 6.08 % |
| locally reacting BEM, Case 2 | 16.04 % | 5.26 % |
| locally reacting FEM, Case 2 | 16.64 % | 7.10 % |

The comparison with the locally reacting model was therefore overstated in the
legacy data and is reported with the corrected values in Sec. IV E of the paper.
The convergence sweep (`data/*_sweep_fixed.csv`) changes by at most 0.2
percentage points and keeps its shape.

## Reproduction

`run_fem_official.sh` reruns the FEM part end to end (single case → local
baseline → M sweep → figures); `fem_official_20260919.log` is the log of the run
that produced the published FEM numbers. `evanescent_check.py` and
`triangle_check_fem.py` contain the branch-selectable mode-matching utilities and
the three-way (mode matching / local / proposed) consistency check.

## Caveat

The 500 Hz / 3000 Hz robustness checks under `docs/freq_check/` were produced
before this correction (legacy branch). Because the pipeline is self-consistent,
the proposed-method errors there are expected to shift only marginally, but they
have not been recomputed.
