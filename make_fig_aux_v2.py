# -*- coding: utf-8 -*-
"""
make_fig_aux_v2.py
==================
Fig.3 / Fig.4 / Fig.7 / Fig.8 を新表記・STIX 書体で再生成する。
(Fig.5/6 の合成図 make_fig_composite_5x2.py と同じ設計思想:
 固定キャンバス・絶対フォント・保存前はみ出しチェック)

【修正内容 (旧図からの変更点)】
  1. 軸ラベルの表記更新:  k_x → k'_Γ / k_Γ,  F_t → F_Γ
  2. 画像内タイトルを全廃 (Fig.3 の "(a)/(b)" 焼き込みは LaTeX 側
     \\fig マクロのサブラベルと二重表記になっていたため)
  3. 書体を STIX (Times 系セリフ + 数式一体) に統一、絶対フォント 8 pt
     (キャンバス寸法 = LaTeX 表示寸法なので縮小されない)
  4. savefig.bbox="standard" 強制 (plot_utils 等の "tight" 汚染対策)
  5. 保存前に tightbbox ではみ出しを自動チェック

【キャンバス寸法 (LaTeX スロットと整合)】
  Fig.3 パネル : 2.45 × 2.30 in  (\\fig{...}{0.35\\linewidth}, figure* 内)
  Fig.4/7/8    : 3.23 × 2.45 in  (\\includegraphics[width=0.95\\columnwidth])

【出力】(results/) — v5-0 の tex が期待するファイル名そのまま
  Cr_case1.eps / Cr_scatter_mode_expansion.eps      (Fig.3 a/b)
  Cr_diagonal.eps                                    (Fig.4)
  convergence_sweep.eps                              (Fig.7)
  singular_values_F.eps                              (Fig.8)
  (各 .pdf も同時出力)

【入力】
  Fig.3 : Cr_case1_M035.npy / Cr_case2_M035.npy   (M=35, キャプション記載値)
  Fig.4 : Cr_case1_M200.npy / Cr_case2_M200.npy   (M=200, 滑らかな対角線)
  Fig.7 : results/bem_sweep_fixed.csv, results/fem_sweep_fixed.csv
  Fig.8 : 入力不要 (F_Γ を内部生成: M=80, Nb=120/801)
  無いファイルはスキップして警告表示。--demo で合成データ動作確認可。

【使い方】
  python make_fig_aux_v2.py            # 本番
  python make_fig_aux_v2.py --demo     # 合成データでレイアウト確認
  cp results/{Cr_case1,Cr_scatter_mode_expansion,Cr_diagonal,convergence_sweep,singular_values_F}.eps paper_figs/
  pdflatex manuscript_hoshika_v5-0  (×2 回)
"""

import os
import sys
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

# =============================================================================
# 共通設定 (合成図と同じ: STIX・絶対フォント・rcParams 汚染対策)
# =============================================================================
FS = 8
_RC = {
    "savefig.bbox":     "standard",
    "font.family":      "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size":        FS,
    "axes.labelsize":   FS,
    "xtick.labelsize":  FS,
    "ytick.labelsize":  FS,
    "legend.fontsize":  FS - 0.5,
    "axes.titlesize":   FS,
}
plt.rcParams.update(_RC)

# ── キャンバス寸法 [in] (= LaTeX 表示寸法) ──
FIG3_W, FIG3_H = 2.26, 2.12      # 0.32*linewidth ≈ 2.26 in (3パネル横並び)
COL_W,  COL_H  = 3.23, 2.45      # 0.95*columnwidth ≈ 3.23 in

SAVE_FMT = ("eps", "pdf")
DEMO = "--demo" in sys.argv

if not DEMO:
    import sim_config as cfg
    K_ACOUSTIC = cfg.K
    LAM        = cfg.LAM
    L_REFL     = cfg.REFLECTOR_LENGTH
    OUT_DIR    = cfg.OUTPUT_DIR
    def cr_path(label, m): return cfg.cr_path(label, m)
else:
    K_ACOUSTIC = 2*np.pi*1500.0/343.5
    LAM        = 343.5/1500.0
    L_REFL     = 4.0
    OUT_DIR    = "results_demo"
    def cr_path(label, m): return f"__demo_no_file_{label}_{m}"

SBP = 2*L_REFL/LAM      # space–bandwidth product 2L/λ ≈ 35


# =============================================================================
# 保存 + はみ出しチェック
# =============================================================================
def save_and_check(fig, stem):
    plt.rcParams.update(_RC)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    ov = [max(0.0, -tb.x0), max(0.0, -tb.y0),
          max(0.0, tb.x1 - w), max(0.0, tb.y1 - h)]
    flag = "  [警告] はみ出し L/B/R/T = " + str(['%.3f' % v for v in ov]) \
           if max(ov) > 0.005 else "  はみ出しOK"
    os.makedirs(OUT_DIR, exist_ok=True)
    for fmt in SAVE_FMT:
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{fmt}"))
    plt.close(fig)
    print(f"  {stem}: 保存{flag}")


# =============================================================================
# Fig.3: |Cr| 行列 (2 パネル個別 EPS, タイトル・(a)(b) 焼き込みなし)
# =============================================================================
def make_fig3(Cr, stem):
    plt.rcParams.update(_RC)
    M  = Cr.shape[0]
    kg = 2*np.pi*np.linspace(-1/LAM, 1/LAM, M)
    ext = [kg[0], kg[-1], kg[-1], kg[0]]           # origin="upper" (旧図と同一)

    fig = plt.figure(figsize=(FIG3_W, FIG3_H))
    ax  = fig.add_axes([0.20, 0.19, 0.555, 0.76])
    im  = ax.imshow(np.abs(Cr), extent=ext, aspect="equal", cmap="Reds",
                    vmin=0, vmax=1.0, origin="upper", interpolation="nearest")
    for kv in (K_ACOUSTIC, -K_ACOUSTIC):
        ax.axhline(kv, color="0.55", lw=0.6, ls="--")
        ax.axvline(kv, color="0.55", lw=0.6, ls="--")
    ax.set_xlabel(r"Incident $k_{\Gamma}'$ (rad/m)", labelpad=2)
    ax.set_ylabel(r"Reflected $k_{\Gamma}$ (rad/m)", labelpad=1)
    ax.tick_params(length=2)

    cax = fig.add_axes([0.775, 0.19, 0.04, 0.76])
    cb  = fig.colorbar(im, cax=cax)
    cb.set_label(r"$|C_{\mathrm{r}}|$", fontsize=FS)
    cb.set_ticks([0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=FS, length=2)
    save_and_check(fig, stem)


# =============================================================================
# Fig.4: 対角成分 |Cr(kΓ,kΓ)|
# =============================================================================
def make_fig4(Cr_dict):
    """旧 Fig.4 → 統合後は Fig.3(c)。キャンバスを (a)(b) と同一に。"""
    plt.rcParams.update(_RC)
    fig = plt.figure(figsize=(FIG3_W, FIG3_H))
    ax  = fig.add_axes([0.175, 0.185, 0.79, 0.775])

    styles = {"case1": dict(color="#1f77b4", ls="-",
                            label="Case 1 (specular)"),
              "case2": dict(color="#d62728", ls="--",
                            label="Case 2 (periodic slit)")}
    for label, Cr in Cr_dict.items():
        M  = Cr.shape[0]
        kg = 2*np.pi*np.linspace(-1/LAM, 1/LAM, M)
        ax.plot(kg, np.abs(np.diag(Cr)), lw=1.2, **styles[label])

    for kv in (K_ACOUSTIC, -K_ACOUSTIC):
        ax.axvline(kv, color="0.55", lw=0.7, ls=":")
    ax.axhline(1.0, color="lightgray", lw=0.6)
    ax.set_xlim(-1.1*K_ACOUSTIC, 1.1*K_ACOUSTIC)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel(r"Wavenumber $k_{\Gamma}$ (rad/m)", labelpad=2)
    ax.set_ylabel(r"$|C_{\mathrm{r}}(k_{\Gamma},k_{\Gamma})|$", labelpad=2)
    ax.tick_params(length=2)
    ax.legend(framealpha=0.9, loc="lower center", fontsize=FS-1.5,
              handlelength=1.6, borderpad=0.3)
    ax.grid(True, ls=":", color="0.85")
    save_and_check(fig, "Cr_diagonal")


# =============================================================================
# Fig.7: M 収束スイープ (bem/fem_sweep_fixed.csv から)
# =============================================================================
def _read_sweep_csv(path):
    """CSV → {列名: np.array}。eps 空欄は NaN。"""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.reader(f))
    head = rows[0]
    cols = {h: [] for h in head}
    for r in rows[1:]:
        for h, v in zip(head, r):
            cols[h].append(float(v) if v not in ("", None) else np.nan)
    return {h: np.array(v) for h, v in cols.items()}


def make_fig7(bem_csv, fem_csv):
    plt.rcParams.update(_RC)
    fig = plt.figure(figsize=(COL_W, COL_H))
    ax  = fig.add_axes([0.13, 0.16, 0.84, 0.80])

    series = [(bem_csv, "case1_eps_cx", "BEM, Case 1 (specular)",
               dict(color="#1f77b4", ls="-",  marker="o", mfc="#1f77b4")),
              (bem_csv, "case2_eps_cx", "BEM, Case 2 (periodic slit)",
               dict(color="#1f77b4", ls="--", marker="s", mfc="white")),
              (fem_csv, "case1_eps_cx", "FEM, Case 1 (specular)",
               dict(color="#d62728", ls="-",  marker="^", mfc="#d62728")),
              (fem_csv, "case2_eps_cx", "FEM, Case 2 (periodic slit)",
               dict(color="#d62728", ls="--", marker="D", mfc="white"))]
    for csv_d, colname, lab, st in series:
        if csv_d is None or colname not in csv_d:
            continue
        m, e = csv_d["M"], csv_d[colname]*100
        ok = ~np.isnan(e)
        ax.plot(m[ok], e[ok], lw=1.0, ms=3.5, label=lab, **st)

    ax.axvline(SBP, color="k", lw=1.0, ls="--")   # Fig.8 と同一スタイル
    ax.text(SBP*1.05, ax.get_ylim()[1]*0.92 if ax.get_ylim()[1] > 0 else 40,
            rf"$2L/\lambda\approx{SBP:.0f}$", fontsize=FS-1, color="k")
    ax.set_xlabel(r"Number of spectral bins $M$", labelpad=2)
    ax.set_ylabel(r"Relative $L^{2}$ error $\varepsilon_{L^{2}}$ (%)",
                  labelpad=2)
    ax.tick_params(length=2)
    ax.legend(framealpha=0.9)
    ax.grid(True, ls=":", color="0.85")
    save_and_check(fig, "convergence_sweep")


# =============================================================================
# Fig.8: F_Γ の特異値スペクトル (内部生成, 入力不要)
# =============================================================================
def make_fig8(M=80, Nb_list=(120, 801)):
    plt.rcParams.update(_RC)
    fig = plt.figure(figsize=(COL_W, COL_H))
    ax  = fig.add_axes([0.16, 0.16, 0.81, 0.80])

    kg = 2*np.pi*np.linspace(-1/LAM, 1/LAM, M)
    styles = {120: dict(color="#1f77b4", ls="-",  marker="o", ms=2.5,
                        label=r"BEM ($N_{\mathrm{b}}=120$)"),
              801: dict(color="#d62728", ls="--", marker="^", ms=2.5,
                        label=r"FEM ($N_{\mathrm{b}}=801$)")}
    for Nb in Nb_list:
        x = np.linspace(-L_REFL/2, L_REFL/2, Nb)      # 一様離散 (√w は定数倍で無影響)
        F = np.exp(-1j*np.outer(kg, x))
        s = np.linalg.svd(F, compute_uv=False)
        ax.semilogy(np.arange(1, M+1), s/s[0], lw=0.9, **styles[Nb])

    ax.axvline(SBP, color="k", lw=1.0, ls="--")
    # EPS は透過非対応 (alpha は不透明にフォールバック) のため、
    # 明示的な淡灰 + zorder=0 で背面に敷く
    ax.axvspan(SBP, M, facecolor="0.92", edgecolor="none", zorder=0)
    ax.annotate(rf"$2L/\lambda\approx{SBP:.0f}$",
                xy=(SBP, 1e-7), xytext=(SBP*0.45, 1e-9),
                fontsize=FS-1, arrowprops=dict(arrowstyle="->", lw=0.6))
    # カーブは i≈62 で床 (1e-15) に達するので、その右側・中段に置く
    txt_region = ax.text(0.87, 0.55, "rank-deficient\nregion",
                         transform=ax.transAxes, fontsize=FS-1.5,
                         color="0.35", style="italic", ha="center", zorder=1)
    ax.set_xlim(0, M)
    ax.set_ylim(1e-16, 3)
    ax.set_xlabel(r"Singular value index $i$", labelpad=2)
    ax.set_ylabel(r"Normalized singular value $\sigma_{i}/\sigma_{1}$",
                  labelpad=1)
    ax.tick_params(length=2)
    ax.legend(framealpha=0.9, loc="upper right")
    ax.grid(True, ls=":", color="0.85")

    # --- 注記テキストとデータ曲線の重なり自動チェック ---
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    bb = txt_region.get_window_extent(ren)
    n_overlap = 0
    for line in ax.get_lines():
        xy = ax.transData.transform(np.column_stack(line.get_data()))
        n_overlap += int(np.sum((xy[:, 0] > bb.x0) & (xy[:, 0] < bb.x1) &
                                (xy[:, 1] > bb.y0) & (xy[:, 1] < bb.y1)))
    if n_overlap:
        print(f"  [警告] 'rank-deficient region' がデータ曲線と {n_overlap} 点重なり"
              " → 位置を調整してください")
    else:
        print("  注記とカーブの重なり: なし")
    save_and_check(fig, "singular_values_F")


# =============================================================================
# デモ用合成データ
# =============================================================================
def _demo_Cr(M, scatter=False):
    Cr = np.eye(M, dtype=complex)
    if scatter:
        kg = 2*np.pi*np.linspace(-1/LAM, 1/LAM, M)
        dk = kg[1]-kg[0]
        shift = int(round(2*np.pi/0.20/dk))          # 2π/T 相当のバンド
        np.fill_diagonal(Cr, 0.45+0.1*np.cos(kg/K_ACOUSTIC*2))
        for s in (+shift, -shift):
            idx = np.arange(max(0, -s), min(M, M-s))
            Cr[idx+s, idx] = 0.35
    return Cr


def _demo_csv():
    Ms = np.array([5, 20, 35, 50, 100, 150, 200])
    def mk(floor, start):
        e2 = floor + (start-floor)*np.exp(-(Ms-5)/18.0) \
             + 0.15*np.sin(Ms/17.0)*(Ms > 50)
        return np.maximum(e2, floor)/100.0
    return ({"M": Ms, "case1_eps_cx": np.full_like(Ms, 2.6, float)/100,
             "case2_eps_cx": mk(2.1, 42)},
            {"M": Ms, "case1_eps_cx": np.full_like(Ms, 6.0, float)/100,
             "case2_eps_cx": mk(6.0, 41)})


# =============================================================================
# メイン
# =============================================================================
def main():
    print(f"[make_fig_aux_v2] 出力先: {OUT_DIR}/  (demo={DEMO})")

    # ── Fig.3 (M=35) ──
    for label, stem, scatter in [("case1", "Cr_case1", False),
                                 ("case2", "Cr_scatter_mode_expansion", True)]:
        p = cr_path(label, 35)
        if os.path.exists(p):
            make_fig3(np.load(p).astype(complex), stem)
        elif DEMO:
            make_fig3(_demo_Cr(35, scatter), stem)
        else:
            print(f"  [skip] {p} なし (cr_builder で M=35 を生成してください)")

    # ── Fig.4 (M=200) ──
    Cr_dict = {}
    for label, scatter in [("case1", False), ("case2", True)]:
        p = cr_path(label, 200)
        if os.path.exists(p):
            Cr_dict[label] = np.load(p).astype(complex)
        elif DEMO:
            Cr_dict[label] = _demo_Cr(200, scatter)
    if Cr_dict:
        make_fig4(Cr_dict)
    else:
        print("  [skip] Cr_diagonal (M=200 の Cr なし)")

    # ── Fig.7 ──
    if DEMO:
        bem_csv, fem_csv = _demo_csv()
    else:
        bem_csv = _read_sweep_csv(os.path.join(OUT_DIR, "bem_sweep_fixed.csv"))
        fem_csv = _read_sweep_csv(os.path.join(OUT_DIR, "fem_sweep_fixed.csv"))
    if bem_csv is not None or fem_csv is not None:
        make_fig7(bem_csv, fem_csv)
    else:
        print("  [skip] convergence_sweep (sweep CSV なし)")

    # ── Fig.8 (入力不要) ──
    make_fig8()

    print("[完了] eps を paper_figs/ にコピーして v5-0 を 2 回コンパイル")


if __name__ == "__main__":
    main()
