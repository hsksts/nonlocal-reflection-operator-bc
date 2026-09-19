# -*- coding: utf-8 -*-
"""
bem_solver_v2_sweep_fixed.py
============================
BEM の M_FREQ スイープ（B̂ 正規化修正版）。

【修正版との違い】
  import 元を bem_solver_v2_single_fixed に変更。
  正規化修正済み _build_Bhat(順変換 Δx・逆変換 Δk/2π)を使うため、
  B̂ は M 非依存となり、誤差は M とともに収束する
  (旧版の M≈50 最小→増大の V 字は正規化バグの産物であった)。

【出力】
  results/bem_sweep_fixed.csv   … M, 各 case の eps_L2(複素) と eps_L2_mag(振幅)
  コンソールに収束テーブル

【前提】
  cr_builder_v2_g1.py で MFREQ_LIST の全 M の Cr を生成済みであること
  (現状の Cr をそのまま使用。energy 正規化等は未適用)。

【使い方】
  1. sim_config.py の MFREQ_LIST / NB_FIXED / RUN_CASES を確認
  2. cr_builder_v2_g1.py で全 M の Cr を生成
  3. このファイルを F5 で実行
"""

import os
import csv
import pathlib

import numpy as np

import sim_config as cfg
from bem_solver_v2_single_fixed import _run_case   # ★ 修正版を使用


def _export_sweep_csv(sweep_data, save_dir, mfreq_list):
    os.makedirs(save_dir, exist_ok=True)
    fpath = os.path.join(save_dir, "bem_sweep_fixed.csv")
    with open(fpath, "w", newline="") as f:
        w = csv.writer(f)
        # ヘッダ: M, <case>_cx, <case>_mag, ...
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
    print(f"  [csv] スイープ結果保存 → {fpath}")


if __name__ == "__main__":

    run_cases      = cfg.RUN_CASES
    Nb             = cfg.NB_FIXED
    save_dir       = cfg.OUTPUT_DIR
    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y
    case_names     = {1: "case1", 2: "case2"}

    print(f"{'='*60}")
    print(f"  BEM M_FREQ スイープ（B̂正規化修正版）")
    print(f"  MFREQ_LIST = {cfg.MFREQ_LIST}  (Nb = {Nb} 固定)")
    print(f"  システム: A = 0.5*I + H + G @ B_hat")
    print(f"{'='*60}")

    sweep_data = {}
    for case_id in run_cases:
        label = case_names[case_id]
        sweep_data[label] = []
        for mf in cfg.MFREQ_LIST:
            path = cfg.cr_path(label, mf)
            if not pathlib.Path(path).exists():
                print(f"  [skip] {path} なし（cr_builder で生成してください）")
                continue
            Cr = np.load(path).astype(complex)
            print(f"  {label}  M={mf:3d} ...", end=" ", flush=True)
            res = _run_case(label, Cr, Nb, obs_xx, obs_yy)
            sweep_data[label].append(res)
            eps_str = (f"ε(cx)={res.eps_L2:.4f}, ε(mag)={res.eps_L2_mag:.4f}"
                       if res.eps_L2 is not None else "参照解なし")
            print(f"完了 ({res.elapsed_s:.1f} s,  {eps_str})")

    # ── 結果テーブル(複素 ε) ──
    print(f"\n{'─'*60}")
    print(f"  M_FREQ スイープ結果 ε_L2(複素)  (Nb = {Nb} 固定)")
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
    print(f"  M_FREQ スイープ結果 ε_L2(振幅)  (Nb = {Nb} 固定)")
    print(f"{'─'*60}")
    print(header)
    for mf in cfg.MFREQ_LIST:
        row = f"  {mf:>5}"
        for lbl in sweep_data:
            hit = [r for r in sweep_data[lbl] if r.M_freq == mf]
            eps = hit[0].eps_L2_mag if hit else None
            row += (f"  {eps:>14.4f}" if eps is not None else f"  {'N/A':>14}")
        print(row)

    _export_sweep_csv(sweep_data, save_dir, cfg.MFREQ_LIST)
    print("\n[完了]")
