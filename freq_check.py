# -*- coding: utf-8 -*-
"""
周波数追試ドライバ（尾本先生コメント対応の検証）
=================================================
同一の物理スケール（L=4 m, T=0.2 m, a=0.5, Nb=120, M=200）のまま
周波数だけを変えて、BEM＋Cr法パイプラインの誤差を確認する。

- 500 Hz  : 低域（余裕側）。T/λ≈0.29 → 全回折次数がエバネッセント
            （C_r は実質スペキュラー的）。BEMは約17要素/λと高解像。
- 3000 Hz : 高域（メッシュ限界側）。BEMは約3.4要素/λ。T/λ≈1.75 →
            伝搬回折次数が増える（打ち切り次数はM=N=4に引き上げ）。

参照解は reference_solver_v2 と同一実装（鏡像法 / MM+角スペクトル合成）。
使い方: python3 freq_check.py <freq_Hz> <M_order> <N_order>
"""
import sys
import time
import numpy as np

import sim_config as cfg


def set_freq(f: float) -> None:
    """sim_config の周波数関連定数を一括更新する。"""
    cfg.FREQ  = f
    cfg.OMEGA = 2.0 * np.pi * f
    cfg.K     = cfg.OMEGA / cfg.C
    cfg.LAM   = cfg.C / f


def main() -> None:
    f     = float(sys.argv[1])
    Mord  = int(sys.argv[2])
    Nord  = int(sys.argv[3])
    set_freq(f)

    # 周波数設定後に import（モジュール定数の再評価は不要な設計を確認済み）
    import reference_solver_v2 as ref
    import cr_builder_v2 as crb
    import bem_solver_v2_single_fixed as bem

    k, lam = cfg.K, cfg.LAM
    Nb, M  = cfg.NB_FIXED, 200
    T, a   = 0.20, 0.50
    twoL_lam = 2.0 * cfg.REFLECTOR_LENGTH / lam

    print(f"=== f={f:.0f} Hz  k={k:.2f}  lam={lam:.4f} m  "
          f"2L/lam={twoL_lam:.1f}  elems/lam={(lam/(4.0/Nb)):.2f}  "
          f"T/lam={T/lam:.2f}  MM orders M=N={Mord} ===", flush=True)

    XX, YY = np.meshgrid(cfg.OBS_X, cfg.OBS_Y)
    obs_pts = np.column_stack([XX.ravel(), YY.ravel()])

    # --- 参照解 ---
    t0 = time.perf_counter()
    p1_ref = ref.compute_field_rigid(XX, YY, 0.0, 0.0, k, cfg.Y_BC)
    p2_ref = ref.compute_field_slit(XX, YY, 0.0, 0.0, k, lam, cfg.Y_BC,
                                    T=T, a=a, M=Mord, N=Nord,
                                    N_kx_synth=500, N_x_bnd=801)
    print(f"  参照解 完了 ({time.perf_counter()-t0:.1f} s)", flush=True)

    # --- Cr 行列 ---
    Cr1 = np.eye(M, dtype=complex)
    Cr2 = crb.build_Cr_case2(k, lam, M, T, a, Mord, Nord)
    n_offdiag = int((np.abs(Cr2 - np.diag(np.diag(Cr2))) > 1e-10).sum())
    print(f"  Cr2: 非対角の非零成分 {n_offdiag} 個", flush=True)

    # --- BEM 実行（両ケース）---
    x_l = -cfg.REFLECTOR_LENGTH / 2.0
    x_r =  cfg.REFLECTOR_LENGTH / 2.0
    elems  = bem._build_elements(x_l, x_r, cfg.Y_BC, Nb)
    mids_x = np.array([el["mid"][0] for el in elems])

    for label, Cr, p_ref in [("Case1", Cr1, p1_ref), ("Case2", Cr2, p2_ref)]:
        t0 = time.perf_counter()
        B      = bem._build_B(Cr, k, lam)
        B_hat  = bem._build_Bhat(B, mids_x, lam)
        p_bnd, _, _ = bem._solve_bem(elems, B_hat, cfg.SOURCE_POS, k)
        p_flat = bem._compute_field(elems, p_bnd, B_hat, cfg.SOURCE_POS,
                                    obs_pts, k)
        r = p_ref.ravel()
        eps = np.linalg.norm(p_flat - r) / np.linalg.norm(r)
        print(f"  {label}: eps_L2 = {eps*100:.2f}%  "
              f"({time.perf_counter()-t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
