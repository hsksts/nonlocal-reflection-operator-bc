# -*- coding: utf-8 -*-
"""
fem_solver_v2_sweep_fixed.py
============================
FEM の M_FREQ スイープ（正規化修正版）。

【修正版との違い】
  import 元を fem_solver_v2_single_fixed に変更。
  block = IntegralN @ Finv @ Y @ F の F/Finv に連続フーリエ対の重み
  (F: Δx, Finv: Δf)を付与した物理正規化を使う。これにより block は
  波数サンプリング数 M(=Nfreq)に非依存となり、誤差は M とともに収束する
  (旧 √N_block 正規化は M を増やすとスケールが破綻していた)。

【重い処理に注意】
  - setup_fem_system()(メッシュ読込・K/M/C 組み立て)は 1 回のみ実行(数分)。
  - 各 M の _run_case は Case ごとに数百秒かかる。MFREQ_LIST が長いと
    総時間が非常に長くなる。論文用には M を絞る(例: [35,50,70,100,150,200])
    ことを推奨。
  - 各 M 完了ごとに CSV を逐次更新保存するので、途中で止めても途中までは残る。

【出力】
  results/fem_sweep_fixed.csv  … M, 各 case の eps_L2(複素)/eps_L2_mag(振幅)

【使い方】
  1. sim_config.py の MFREQ_LIST / RUN_CASES / MESH_PATH を確認
     (FEM は重いので MFREQ_LIST を論文用の数点に絞ることを推奨)
  2. cr_builder_v2_g1.py で全 M の Cr を生成
  3. このファイルを F5 で実行
"""

import os
import csv
import time
import pathlib

import numpy as np

import sim_config as cfg
from fem_solver_v2_single_fixed import setup_fem_system, _run_case  # ★ 修正版


def _export_sweep_csv(sweep_data, save_dir, mfreq_list):
    os.makedirs(save_dir, exist_ok=True)
    fpath = os.path.join(save_dir, "fem_sweep_fixed.csv")
    with open(fpath, "w", newline="") as f:
        w = csv.writer(f)
        header = ["M"]
        for label in sweep_data:
            header += [f"{label}_eps_cx", f"{label}_eps_mag"]
        w.writerow(header)
        for mf in mfreq_list:
            row = [mf]
            for label, results in sweep_data.items():
                hit = [r for r in results if r.M_freq == mf]
                if hit and hit[0].eps_L2 is not None:
                    row += [f"{hit[0].eps_L2:.6f}", f"{hit[0].eps_L2_mag:.6f}"]
                else:
                    row += ["", ""]
            w.writerow(row)
    print(f"  [csv] スイープ結果保存(更新) → {fpath}")


if __name__ == "__main__":

    run_cases   = cfg.RUN_CASES
    save_dir    = cfg.OUTPUT_DIR
    case_names  = {1: "case1", 2: "case2"}

    print(f"{'='*60}")
    print(f"  FEM M_FREQ スイープ（正規化修正版）")
    print(f"  MFREQ_LIST = {cfg.MFREQ_LIST}")
    print(f"{'='*60}")

    # ── 共有前処理(メッシュ読込・K/M/C 組み立て、数分) ──
    print("\n[setup] メッシュ読込・K/M/C 組み立て中(数分)...")
    t_setup = time.perf_counter()
    fem = setup_fem_system()
    points, triangles        = fem["points"], fem["triangles"]
    K_csr, M_csr, C_base_csr = fem["K_csr"], fem["M_csr"], fem["C_base_csr"]
    N_block, C_offset        = fem["N_block"], fem["C_offset"]
    bnd_x_refl               = fem["bnd_x_refl"]
    print(f"[setup] 完了 ({time.perf_counter()-t_setup:.1f} s),  N_block={N_block}")

    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y

    sweep_data = {case_names[c]: [] for c in run_cases}

    # M を外側ループにして、各 M 完了ごとに CSV を逐次更新
    for mf in cfg.MFREQ_LIST:
        for case_id in run_cases:
            label = case_names[case_id]
            path = cfg.cr_path(label, mf)
            if not pathlib.Path(path).exists():
                print(f"  [skip] {path} なし（cr_builder で生成してください）")
                continue
            Cr = np.load(path).astype(np.complex128)
            print(f"  {label}  M={mf:3d} ...", end=" ", flush=True)
            t0 = time.perf_counter()
            res = _run_case(label, Cr,
                            points, triangles,
                            K_csr, M_csr, C_base_csr,
                            N_block, C_offset,
                            obs_xx, obs_yy,
                            bnd_x_refl=bnd_x_refl)
            sweep_data[label].append(res)
            eps_str = (f"ε(cx)={res.eps_L2:.4f}, ε(mag)={res.eps_L2_mag:.4f}"
                       if res.eps_L2 is not None else "参照解なし")
            print(f"完了 ({time.perf_counter()-t0:.1f} s,  {eps_str})")
        # 各 M 完了ごとに CSV 更新(途中中断でも残る)
        _export_sweep_csv(sweep_data, save_dir, cfg.MFREQ_LIST)

    # ── 結果テーブル(複素 ε) ──
    print(f"\n{'─'*60}")
    print(f"  M_FREQ スイープ結果 ε_L2(複素)  (N_block = {N_block})")
    print(f"{'─'*60}")
    header = f"  {'M':>5}"
    for lbl in sweep_data:
        header += f"  {lbl:>14}"
    print(header)
    for mf in cfg.MFREQ_LIST:
        row = f"  {mf:>5}"
        for lbl in sweep_data:
            hit = [r for r in sweep_data[lbl] if r.M_freq == mf]
            eps = hit[0].eps_L2 if hit else None
            row += (f"  {eps:>14.4f}" if eps is not None else f"  {'N/A':>14}")
        print(row)

    # ── 結果テーブル(振幅 ε) ──
    print(f"\n{'─'*60}")
    print(f"  M_FREQ スイープ結果 ε_L2(振幅)  (N_block = {N_block})")
    print(f"{'─'*60}")
    print(header)
    for mf in cfg.MFREQ_LIST:
        row = f"  {mf:>5}"
        for lbl in sweep_data:
            hit = [r for r in sweep_data[lbl] if r.M_freq == mf]
            eps = hit[0].eps_L2_mag if hit else None
            row += (f"  {eps:>14.4f}" if eps is not None else f"  {'N/A':>14}")
        print(row)

    print("\n[完了]")
