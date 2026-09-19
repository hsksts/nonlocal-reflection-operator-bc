#!/bin/bash
# =============================================================================
# run_fem_official.sh -- full FEM reproduction: single run, local-admittance
# baseline, M sweep, and regeneration of Figs. 4-6.
# Run from the code directory (use the same python3 environment as for the
# other scripts):
#   bash run_fem_official.sh 2>&1 | tee fem_official_$(date +%Y%m%d).log
# Prerequisites:
#   mode_matching_utils.ky_complex uses the decaying branch (+i*kappa),
#   ref_case2.npy and Cr_case2_M{005..200}.npy regenerated with it, and
#   results/bem_*_M200_p*.npy / bem_loc_* computed with the same branch.
# Approximate runtime: 1) 10-20 min  2) 10-20 min  3) several hours (7 values of M x 2 cases)
# =============================================================================
set -e
cd "$(dirname "$0")"
echo "=== 1) proposed FEM, single run (Case 1/2, M=200) -> results/fem_case{1,2}_M200_pobs.npy ==="
python3 fem_solver_v2_single_fixed.py
echo "=== 2) local-admittance FEM -> results/fem_loc_case{1,2}_pobs.npy ==="
python3 fem_solver_local_v3.py
echo "=== 3) FEM M sweep -> results/fem_sweep_fixed.csv (long; the CSV is kept if interrupted) ==="
python3 fem_solver_v2_sweep_fixed.py
echo "=== 4) regenerate figures ==="
python3 make_fig_composite_5x2_rev5.py     # Figs. 4/5: results/g5_case{1,2}_grid.eps (expected case2 eps: 2.30 / 5.26 / 6.08 / 7.10 %)
python3 make_fig_aux_v2.py                 # Fig. 3(a-c), Fig. 6 (convergence_sweep), Fig. 7 (singular_values_F)
echo "=== 5) figures are in results/: g5_case1_grid.eps (Fig. 4), g5_case2_grid.eps (Fig. 5), convergence_sweep.eps (Fig. 6) ==="
echo "[done] values quoted in the text: Case 1 6.0% / Case 2 6.1% (proposed FEM), 7.1% (local FEM), FEM sweep at M=200 ~ 6.1%"
