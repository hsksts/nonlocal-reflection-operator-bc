#!/bin/bash
# =============================================================================
# run_fem_official.sh — FEM 公式再実行（ky_complex 枝修正後、JASA 投稿用 Fig.5/6 更新）
# 実行場所: code/  （ python3 は Spyder と同じ環境のものを使うこと ）
#   bash run_fem_official.sh 2>&1 | tee fem_official_$(date +%Y%m%d).log
# 前提（すべてコミット済みのはず）:
#   mode_matching_utils.ky_complex = +iκ（decay 枝）, ref_case2.npy 再生成済み,
#   Cr_case2_M{005..200}.npy 再生成済み, results/bem_*_M200_p*.npy・bem_loc_* は decay 枝版
# 所要時間の目安: 1) 10〜20 分  2) 10〜20 分  3) 数時間（M=7点×2ケース）
# =============================================================================
set -e
cd "$(dirname "$0")"
echo "=== 1) 提案法 FEM 単発 (Case1/2, M=200) → results/fem_case{1,2}_M200_pobs.npy ==="
python3 fem_solver_v2_single_fixed.py
echo "=== 2) ローカルアドミタンス FEM → results/fem_loc_case{1,2}_pobs.npy ==="
python3 fem_solver_local_v3.py
echo "=== 3) FEM M スイープ → results/fem_sweep_fixed.csv（長時間。途中中断でも CSV は残る）==="
python3 fem_solver_v2_sweep_fixed.py
echo "=== 4) 図の再生成 ==="
python3 make_fig_composite_5x2_rev5.py     # Fig.5/6: results/g5_case{1,2}_grid.eps（期待値: case2 = 2.30 / 5.26 / 6.08 / 7.10 %）
python3 make_fig_aux_v2.py                 # Fig.3(a-c), Fig.7(convergence_sweep), Fig.8(singular_values_F)
echo "=== 5) paper_figs/ と投稿フォルダへコピー ==="
cp results/g5_case1_grid.eps results/g5_case2_grid.eps results/convergence_sweep.eps ../paper_figs/
cp results/g5_case1_grid.eps ../submission_JASA_20260919/01_manuscript_upload/Fig4.eps
cp results/g5_case2_grid.eps ../submission_JASA_20260919/01_manuscript_upload/Fig5.eps
cp results/convergence_sweep.eps ../submission_JASA_20260919/01_manuscript_upload/Fig6.eps
echo "[done] 本文数値の照合: Case1 6.0% / Case2 6.1%(提案 FEM), 7.1%(ローカル FEM), FEM スイープ M=200 ≈ 6.1%"
