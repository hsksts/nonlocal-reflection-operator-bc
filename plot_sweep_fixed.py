# -*- coding: utf-8 -*-
"""
plot_sweep_fixed.py
===================
BEM/FEM の M スイープ結果(正規化修正版)から、論文 Fig.6 相当の
収束カーブを 1 枚にまとめて描画する。

【入力】
  results/bem_sweep_fixed.csv   (bem_solver_v2_sweep_fixed.py が出力)
  results/fem_sweep_fixed.csv   (fem_solver_v2_sweep_fixed.py が出力)
  CSV 形式: M, case1_eps_cx, case1_eps_mag, case2_eps_cx, case2_eps_mag

【出力】
  results/convergence_sweep.pdf / .png / .eps

【スタイル】
  現行 plot_utils.save_sweep_figure を踏襲:
    BEM = 青系, FEM = 赤系 / Case1 = 実線・中実, Case2 = 破線・中抜き
  縦軸 = 相対 L2 誤差(対数), 横軸 = M。2L/λ≈35 に縦点線。

【誤差種別】
  ERR_KIND = "cx"  : 複素場 L2(論文式に対応)
  ERR_KIND = "mag" : 振幅ベース(診断用)
  両方描くと混むので片方ずつ。デフォルトは複素場(cx)。

【使い方】
  両 sweep を実行して CSV が揃った後、F5 で実行。
  FEM がまだ途中でも、CSV にある M までで描画する(中間保存対応)。
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

import sim_config as cfg

ERR_KIND = "cx"       # "cx"(複素) or "mag"(振幅)
SAVE_DIR = cfg.OUTPUT_DIR


def _read_sweep_csv(path, err_kind):
    """CSV を読み、{case_label: [(M, eps), ...]} を返す。"""
    if not os.path.exists(path):
        print(f"  [warn] CSV が見つかりません: {path}")
        return {}
    out = {"case1": [], "case2": []}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        col1 = f"case1_eps_{err_kind}"
        col2 = f"case2_eps_{err_kind}"
        for row in reader:
            try:
                M = int(float(row["M"]))
            except (KeyError, ValueError):
                continue
            for case, col in [("case1", col1), ("case2", col2)]:
                v = row.get(col, "")
                if v not in ("", None):
                    try:
                        out[case].append((M, float(v)))
                    except ValueError:
                        pass
    for c in out:
        out[c].sort(key=lambda t: t[0])
    return out


STYLES = {
    ("BEM", "case1"): dict(color="#2166ac", marker="o", linestyle="-",
                           markerfacecolor="#2166ac", markeredgecolor="#2166ac",
                           markersize=7, linewidth=1.8,
                           label="BEM, Case 1 (specular)"),
    ("BEM", "case2"): dict(color="#2166ac", marker="s", linestyle="--",
                           markerfacecolor="white", markeredgecolor="#2166ac",
                           markersize=7, linewidth=1.8, markeredgewidth=1.5,
                           label="BEM, Case 2 (periodic slit)"),
    ("FEM", "case1"): dict(color="#d6604d", marker="^", linestyle="-",
                           markerfacecolor="#d6604d", markeredgecolor="#d6604d",
                           markersize=7, linewidth=1.8,
                           label="FEM, Case 1 (specular)"),
    ("FEM", "case2"): dict(color="#d6604d", marker="D", linestyle="--",
                           markerfacecolor="white", markeredgecolor="#d6604d",
                           markersize=7, linewidth=1.8, markeredgewidth=1.5,
                           label="FEM, Case 2 (periodic slit)"),
}


def main():
    bem = _read_sweep_csv(os.path.join(SAVE_DIR, "bem_sweep_fixed.csv"), ERR_KIND)
    fem = _read_sweep_csv(os.path.join(SAVE_DIR, "fem_sweep_fixed.csv"), ERR_KIND)

    fig, ax = plt.subplots(figsize=(6.2, 4.4))

    for solver, data in [("BEM", bem), ("FEM", fem)]:
        for case in ["case1", "case2"]:
            pts = data.get(case, [])
            if not pts:
                continue
            Ms = [m for m, e in pts]
            eps = [e * 100.0 for m, e in pts]   # % 表示
            ax.plot(Ms, eps, **STYLES[(solver, case)])

    # 2L/λ 閾値
    twoL_over_lam = 2.0 * cfg.REFLECTOR_LENGTH / cfg.LAM
    ax.axvline(twoL_over_lam, color="gray", linestyle=":", linewidth=1.2)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(0, ymax)   # lin 軸は 0 から
    ax.text(twoL_over_lam*1.03, ymax*0.9,
            r"$2L/\lambda \approx %.0f$" % twoL_over_lam,
            color="gray", fontsize=10, rotation=0, va="top")

    ax.set_xlabel(r"Number of spectral bins $M$")
    ylabel = (r"Relative $L^2$ error $\varepsilon_{L^2}$ (%)"
              if ERR_KIND == "cx"
              else r"Relative $L^2$ error, magnitude (%)")
    ax.set_ylabel(ylabel)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    plt.tight_layout()

    os.makedirs(SAVE_DIR, exist_ok=True)
    fp_pdf = os.path.join(SAVE_DIR, "convergence_sweep.pdf")
    fp_png = os.path.join(SAVE_DIR, "convergence_sweep.png")
    fp_eps = os.path.join(SAVE_DIR, "convergence_sweep.eps")
    fig.savefig(fp_pdf, bbox_inches="tight")
    fig.savefig(fp_png, dpi=160, bbox_inches="tight")
    fig.savefig(fp_eps, format="eps", bbox_inches="tight")   # LaTeX 直接挿入用
    print(f"  [fig] → {fp_pdf}")
    print(f"  [fig] → {fp_png}")
    print(f"  [fig] → {fp_eps}")

    # 数値サマリも出力
    print(f"\n  収束サマリ(ε_{ERR_KIND}):")
    for solver, data in [("BEM", bem), ("FEM", fem)]:
        for case in ["case1", "case2"]:
            pts = data.get(case, [])
            if pts:
                s = ", ".join(f"M{m}:{e*100:.1f}%" for m, e in pts)
                print(f"    {solver} {case}: {s}")
    plt.show()


if __name__ == "__main__":
    main()
