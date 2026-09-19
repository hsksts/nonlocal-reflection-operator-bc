# -*- coding: utf-8 -*-
"""
freq_check_fem_fields.py — FEM 周波数追試（音場保存版）
====================================================================
同一の物理スケール（L=4 m, T=0.2 m, a=0.5, M=200, 同一メッシュ・PML設定）
のまま周波数だけを変えて、FEM＋Cr法パイプラインの誤差を確認する。

使い方（このファイルを code/ フォルダに置いて実行）:
    python3 freq_check_fem_fields.py 1500 2 2    # まず基準の再現確認（6.0/6.2%が出るはず）
    python3 freq_check_fem_fields.py 500  2 2    # 低域（余裕側）
    python3 freq_check_fem_fields.py 3000 4 4    # 高域（メッシュ限界側、MM打切り±4）

引数: <周波数Hz> <MM打切りM> <MM打切りN>

注意:
  - 既存の ref_case*.npy / results/ は一切上書きしません
    （参照解はメモリ上で生成し、_load_reference を差し替えて使用）。
  - PML伸長係数は cfg.K に依存するため、周波数ごとにメッシュ組み立てを
    やり直します（setup_fem_system を再実行）。
  - 3000 Hz は伝搬回折次数が±3まで増えるため MM 打切りを ±4 に上げてください。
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
    f    = float(sys.argv[1])
    Mord = int(sys.argv[2])
    Nord = int(sys.argv[3])
    set_freq(f)

    # 周波数設定後に import
    import reference_solver_v2 as ref
    import cr_builder_v2 as crb
    import fem_solver_v2_single_fixed as fem

    k, lam = cfg.K, cfg.LAM
    M      = 200
    T, a   = 0.20, 0.50

    print(f"=== FEM  f={f:.0f} Hz  k={k:.2f}  lam={lam:.4f} m  "
          f"2L/lam={2*cfg.REFLECTOR_LENGTH/lam:.1f}  T/lam={T/lam:.2f}  "
          f"MM orders M=N={Mord} ===", flush=True)

    # ── 参照解（メモリ上に生成、ファイルは書かない）─────────────────────
    XX, YY = np.meshgrid(cfg.OBS_X, cfg.OBS_Y)
    t0 = time.perf_counter()
    p1_ref = ref.compute_field_rigid(XX, YY, 0.0, 0.0, k, cfg.Y_BC)
    p2_ref = ref.compute_field_slit(XX, YY, 0.0, 0.0, k, lam, cfg.Y_BC,
                                    T=T, a=a, M=Mord, N=Nord,
                                    N_kx_synth=500, N_x_bnd=801)
    refs = {"case1": p1_ref, "case2": p2_ref}
    print(f"  参照解 完了 ({time.perf_counter()-t0:.1f} s)", flush=True)

    # _load_reference を差し替え（既存 ref_case*.npy を汚さないため）
    fem._load_reference = lambda label, shape: (
        refs[label] if refs[label].shape == shape else None)

    # ── Cr 行列 ──────────────────────────────────────────────────────────
    Cr1 = np.eye(M, dtype=complex)
    Cr2 = crb.build_Cr_case2(k, lam, M, T, a, Mord, Nord)

    # ── FEM 系の組み立て（PMLがKに依存するため周波数ごとに再構築）────────
    t0  = time.perf_counter()
    sy  = fem.setup_fem_system()
    print(f"  FEM 組み立て 完了 ({time.perf_counter()-t0:.1f} s)", flush=True)

    # ── 両ケース実行（音場を fields/ に保存）────────────────────────────
    import os
    os.makedirs("fields", exist_ok=True)
    tag = f"{int(f):04d}"
    for label, Cr in [("case1", Cr1), ("case2", Cr2)]:
        res = fem._run_case(label, Cr,
                            sy["points"], sy["triangles"],
                            sy["K_csr"], sy["M_csr"], sy["C_base_csr"],
                            sy["N_block"], sy["C_offset"],
                            cfg.OBS_X, cfg.OBS_Y,
                            bnd_x_refl=sy["bnd_x_refl"])
        np.save(f"fields/fem_{label}_f{tag}_pobs.npy", res.p_obs)
        np.save(f"fields/fem_{label}_f{tag}_pref.npy", refs[label])
        eps = res.eps_L2
        print(f"  {label}: eps_L2 = {eps*100:.2f}%  "
              f"({res.elapsed_s:.1f} s)" if eps is not None
              else f"  {label}: 参照解の形状不一致", flush=True)

    print("[done]", flush=True)


if __name__ == "__main__":
    main()
