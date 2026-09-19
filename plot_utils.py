"""
plot_utils.py
=============
BEM / FEM 共通の論文用描画ユーティリティ

【設計方針】
  - 1枚の図ごとに個別ファイルとして保存
  - BEM・FEM・参照解で field_vmax を統一（参照解の 98 パーセンタイルを基準）
  - 誤差図の diff_vmax は postprocess.py が全4組から統一値を算出して渡す
  - タイトル・ラベルは論文を意識した英語表記
"""

import os
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import sim_config as cfg

# =============================================================================
# グローバルスタイル
# =============================================================================
plt.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 12,
    "axes.labelsize"   : 13,
    "axes.titlesize"   : 12,
    "xtick.labelsize"  : 11,
    "ytick.labelsize"  : 11,
    "legend.fontsize"  : 11,
    "figure.dpi"       : 200,
    "savefig.dpi"      : 300,
    "savefig.bbox"     : "tight",
})

CMAP_FIELD = "Reds"
CMAP_DIFF  = "Blues"

CASE_DISPLAY = {
    "case1": "Case 1 (specular reflector)",
    "case2": "Case 2 (periodic-slit reflector)",
}
SOLVER_DISPLAY = {
    "BEM"              : "BEM (Cr method)",
    "FEM"              : "FEM (Cr method)",
    "BEM_loc"          : "BEM (local impedance)",
    "FEM_loc"          : "FEM (local impedance)",
    "BEM_loc_tuned"    : "BEM (local, angle-tuned)",
    "FEM_loc_tuned"    : "FEM (local, angle-tuned)",
    "BEM_geom"         : "BEM (geometric)",            # 旧, 後方互換用
    "BEM_geom_slotted" : "BEM (geom: slotted plate)",
    "BEM_geom_pillar"  : "BEM (geom: pillar array)",
    "Ref"              : "Reference (mode-matching)",
}


# =============================================================================
# vmax ヘルパー
# =============================================================================
def get_unified_vmax(case_label: str, p_solver: np.ndarray) -> float:
    """
    field_vmax を ref_*.npy の 98 パーセンタイルで統一する。
    参照解がない場合はソルバー結果を使用。
    """
    fname = f"ref_{case_label}.npy"
    if pathlib.Path(fname).exists():
        ref = np.abs(np.load(fname)).ravel()
        ref = ref[~np.isnan(ref)]
        if ref.size > 0:
            return float(np.percentile(ref, 98))
    p = np.abs(p_solver).ravel()
    p = p[~np.isnan(p)]
    return float(np.percentile(p, 98)) if p.size > 0 else 1.0


# =============================================================================
# 軸共通設定
# =============================================================================
def _setup_field_ax(ax, ext, title, cbar_label, data, cmap, vmin, vmax):
    im = ax.imshow(data, origin="lower", extent=ext,
                   aspect="equal", cmap=cmap,
                   vmin=vmin, vmax=vmax, interpolation="bilinear")
    cb = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(cbar_label, fontsize=12)
    cb.locator = ticker.MaxNLocator(nbins=5)
    cb.update_ticks()
    ax.set_xlabel("$x$ (m)", labelpad=7)
    ax.set_ylabel("$y$ (m)", labelpad=7)
    ax.set_title(title, pad=12)
    ax.axhline(y=cfg.Y_BC, color="gray", linewidth=0.8,
               linestyle="--", alpha=0.6)
    ax.plot(cfg.SOURCE_POS[0], cfg.SOURCE_POS[1],
            "k*", markersize=7, zorder=5)
    return im


# =============================================================================
# 個別音場図
# =============================================================================
def save_field_figure(p_data, obs_xx, obs_yy,
                      case_label, solver, vmax, save_dir,
                      M_freq=None, eps_L2=None):
    """|p| の音場図を 1 枚の PDF として保存する。"""
    ext      = [obs_xx[0], obs_xx[-1], obs_yy[0], obs_yy[-1]]
    case_str = CASE_DISPLAY.get(case_label, case_label)

    if solver == "Ref":
        title = f"Reference solution\n{case_str}"
    else:
        m_str   = f"$M = {M_freq}$" if M_freq is not None else ""
        eps_str = (f",  $\\varepsilon_{{L^2}} = {eps_L2:.3f}$"
                   if eps_L2 is not None else "")
        inner = f"{m_str}{eps_str}"
        # M も eps も無いときは空かっこ "()" を付けない
        paren = f"  ({inner})" if inner else ""
        title = (f"{SOLVER_DISPLAY.get(solver, solver)}"
                 f"{paren}\n{case_str}")

    fig, ax = plt.subplots(figsize=(5.0, 5.2))
    _setup_field_ax(ax, ext, title, "$|p|$",
                    np.abs(p_data), CMAP_FIELD, 0, vmax)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    # ファイル名を LaTeX 規約に合わせる
    if solver == "Ref":
        fname = f"mode_matching_{case_label}.pdf"
    elif solver == "BEM":
        fname = f"bem_abs_{case_label}.pdf"
    elif solver == "FEM":
        fname = f"fem_abs_{case_label}.pdf"
    elif solver == "BEM_loc":
        fname = f"bem_loc_abs_{case_label}.pdf"
    elif solver == "FEM_loc":
        fname = f"fem_loc_abs_{case_label}.pdf"
    elif solver == "BEM_loc_tuned":
        fname = f"bem_loc_tuned_abs_{case_label}.pdf"
    elif solver == "FEM_loc_tuned":
        fname = f"fem_loc_tuned_abs_{case_label}.pdf"
    elif solver == "BEM_geom":
        fname = f"bem_geom_abs_{case_label}.pdf"
    elif solver == "BEM_geom_slotted":
        fname = f"bem_geom_slotted_abs_{case_label}.pdf"
    elif solver == "BEM_geom_pillar":
        fname = f"bem_geom_pillar_abs_{case_label}.pdf"
    else:
        fname = f"{solver.lower()}_{case_label}_field.pdf"
    _save(fig, save_dir, fname)
    plt.show()


# =============================================================================
# 誤差図（diff_vmax を外部から受け取る）
# =============================================================================
def save_diff_figure(p_data, p_ref, obs_xx, obs_yy,
                     case_label, solver, diff_vmax, save_dir,
                     eps_L2=None):
    """
    |p - p_ref| の誤差図を 1 枚の PDF として保存する。

    Parameters
    ----------
    diff_vmax : float
        カラーバー上限。postprocess.py が全4組から統一値を算出して渡す。
    """
    ext      = [obs_xx[0], obs_xx[-1], obs_yy[0], obs_yy[-1]]
    case_str = CASE_DISPLAY.get(case_label, case_label)
    eps_str  = (f"$\\varepsilon_{{L^2}} = {eps_L2:.3f}$"
                if eps_L2 is not None else "")
    title = (f"{SOLVER_DISPLAY.get(solver, solver)}:  "
             f"$|p - p_{{\\mathrm{{ref}}}}|$  {eps_str}\n{case_str}")

    diff = np.abs(np.abs(p_data) - np.abs(p_ref))

    fig, ax = plt.subplots(figsize=(5.0, 5.2))
    _setup_field_ax(ax, ext, title,
                    "$|p - p_{\\mathrm{ref}}|$",
                    diff, CMAP_DIFF, 0, diff_vmax)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    # ファイル名を LaTeX 規約に合わせる
    fname = f"abs_diff_{case_label}_{solver.lower()}.pdf"
    _save(fig, save_dir, fname)
    plt.show()


# =============================================================================
# Cr 法 vs 局所インピーダンス法 の対比図 (v3 新規)
# =============================================================================
def save_pair_diff_figure(p_a, p_b, obs_xx, obs_yy,
                          case_label, label_a, label_b,
                          diff_vmax, save_dir,
                          eps_L2=None,
                          fname_stem=None):
    """
    2つの数値解 p_a, p_b の絶対値差 |p_a - p_b| を 1 枚の PDF として保存する。

    用途: Cr 法（提案手法）と局所インピーダンス法（通常メッシュ）の比較。
    両者の差が小さいことを示すことで「Cr 法は通常メッシュ法と遜色ない精度」
    という主張を裏付ける。

    Parameters
    ----------
    p_a, p_b : ndarray (Ny, Nx) complex
        比較する2つの音場。
    label_a, label_b : str
        ラベル（タイトルとファイル名に使用）。SOLVER_DISPLAY のキーを想定。
    diff_vmax : float
        カラーバー上限（全ペアで統一するため外部で算出して渡す）。
    eps_L2 : float, optional
        相対 L2 差 ‖p_a - p_b‖ / ‖p_a‖ または ‖p_b‖（外部で計算済みのものを渡す）。
    fname_stem : str, optional
        ファイル名のステム。省略時は "cr_vs_loc_{case}_{solver}.pdf" を自動生成。
    """
    ext      = [obs_xx[0], obs_xx[-1], obs_yy[0], obs_yy[-1]]
    case_str = CASE_DISPLAY.get(case_label, case_label)
    disp_a   = SOLVER_DISPLAY.get(label_a, label_a)
    disp_b   = SOLVER_DISPLAY.get(label_b, label_b)
    eps_str  = (f"  $\\varepsilon_{{L^2}} = {eps_L2:.3f}$"
                if eps_L2 is not None else "")
    title = (f"$|p_{{\\mathrm{{Cr}}}} - p_{{\\mathrm{{loc}}}}|$:  "
             f"{disp_a} vs {disp_b}{eps_str}\n{case_str}")

    diff = np.abs(np.abs(p_a) - np.abs(p_b))

    fig, ax = plt.subplots(figsize=(5.0, 5.2))
    _setup_field_ax(ax, ext, title,
                    "$|p_{\\mathrm{Cr}} - p_{\\mathrm{loc}}|$",
                    diff, CMAP_DIFF, 0, diff_vmax)
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    if fname_stem is None:
        # 例: "BEM" + "BEM_loc" → "cr_vs_loc_case1_bem.pdf"
        base = label_a.replace("_loc", "").lower()
        fname = f"cr_vs_loc_{case_label}_{base}.pdf"
    else:
        fname = f"{fname_stem}.pdf"
    _save(fig, save_dir, fname)
    plt.show()



# =============================================================================
def save_combined_sweep_figure(bem_sweep: dict, fem_sweep: dict,
                                save_dir: str,
                                Nb_bem: int = None,
                                Nb_fem: int = None) -> None:
    """
    BEM と FEM の M スイープ収束結果を 1 枚の図に重ねて保存する（論文品質）。
    """
    # ── スタイル定義 ──────────────────────────────────────────────────────
    # BEM: 青系・中実マーカー / FEM: 赤系・中抜きマーカー
    # Case 1: 実線・丸  /  Case 2: 破線・四角
    styles = {
        ("BEM", "case1"): dict(
            color="#2166ac", marker="o", linestyle="-",
            markerfacecolor="#2166ac", markeredgecolor="#2166ac",
            markersize=7, linewidth=1.8,
            label="BEM, Case 1 (specular)"),
        ("BEM", "case2"): dict(
            color="#2166ac", marker="s", linestyle="--",
            markerfacecolor="white", markeredgecolor="#2166ac",
            markersize=7, linewidth=1.8, markeredgewidth=1.5,
            label="BEM, Case 2 (periodic slit)"),
        ("FEM", "case1"): dict(
            color="#d6604d", marker="^", linestyle="-",
            markerfacecolor="#d6604d", markeredgecolor="#d6604d",
            markersize=7, linewidth=1.8,
            label="FEM, Case 1 (specular)"),
        ("FEM", "case2"): dict(
            color="#d6604d", marker="D", linestyle="--",
            markerfacecolor="white", markeredgecolor="#d6604d",
            markersize=7, linewidth=1.8, markeredgewidth=1.5,
            label="FEM, Case 2 (periodic slit)"),
    }

    # ── 描画 ──────────────────────────────────────────────────────────────
    # 凡例を右外に出すため右マージンを広く取る
    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    plotted = False
    for label, pts in bem_sweep.items():
        mfs = [m for m, e in pts if e is not None and not np.isnan(e)]
        eps = [e for m, e in pts if e is not None and not np.isnan(e)]
        if mfs:
            st = styles.get(("BEM", label), {})
            ax.semilogy(mfs, eps, **st)
            plotted = True

    for label, pts in fem_sweep.items():
        mfs = [m for m, e in pts if e is not None and not np.isnan(e)]
        eps = [e for m, e in pts if e is not None and not np.isnan(e)]
        if mfs:
            st = styles.get(("FEM", label), {})
            ax.semilogy(mfs, eps, **st)
            plotted = True

    if not plotted:
        plt.close(fig)
        return

    # ── 軸・凡例・タイトル ────────────────────────────────────────────────
    # タイトル: Nb 情報をサブタイトル的に括弧書きで
    ax.set_title(
        "Convergence with respect to $M$",
        pad=10, fontsize=12)

    ax.set_xlabel("Number of wavenumber bins $M$", labelpad=7)
    ax.set_ylabel("Relative $L^2$ error  $\\varepsilon_{{L^2}}$", labelpad=7)

    # y 軸: major（10^n）+ minor（2〜9×10^n）tick を表示して値が読みやすくする
    import matplotlib.ticker as mticker
    # major tick: 1×, 2×, 5× per decade にラベルを確実に表示
    # カスタムフォーマッターで間引きを回避
    ax.yaxis.set_major_locator(
        mticker.LogLocator(base=10, subs=[1, 2, 5], numticks=100))

    def _log_label(val, _):
        """1×, 2×, 5× の位置のみラベルを返す。"""
        import math
        if val <= 0:
            return ""
        exp  = math.floor(math.log10(val) + 1e-9)
        mant = round(val / 10**exp, 6)
        if   abs(mant - 1) < 0.05:
            return f"$10^{{{exp}}}$"
        elif abs(mant - 2) < 0.1:
            return f"$2 \\times 10^{{{exp}}}$"
        elif abs(mant - 5) < 0.2:
            return f"$5 \\times 10^{{{exp}}}$"
        return ""

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_log_label))
    ax.yaxis.set_minor_locator(
        mticker.LogLocator(base=10, subs=[3,4,6,7,8,9], numticks=100))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis="y", which="major", length=5, width=0.8)
    ax.tick_params(axis="y", which="minor", length=3, width=0.5)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6,
            color="gray", alpha=0.45)

    # 凡例を Axes の上外側に配置（データ線と重ならない）
    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        edgecolor="gray",
        fontsize=9,
        handlelength=1.8,
        columnspacing=1.0,
        handletextpad=0.5,
        borderaxespad=0.0,
    )

    # スパインをシンプルに（上・右を消す）
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 凡例が Axes 上方にはみ出すため上余白を確保
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    _save_with_bbox(fig, save_dir, "convergence_sweep.pdf")
    plt.show()


# ソルバー単体用（単独実行時に各自保存したい場合）
def save_sweep_figure(sweep_data: dict, solver: str, save_dir: str,
                      N_fixed: int = None) -> None:
    """単一ソルバーのスイープ収束グラフを保存する（単独実行用）。"""
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    styles = {
        "case1": dict(marker="o", linestyle="-",  color="#1f77b4",
                      label="Case 1 (specular)"),
        "case2": dict(marker="s", linestyle="--", color="#d62728",
                      label="Case 2 (periodic-slit)"),
    }
    plotted = False
    for label, results in sweep_data.items():
        mfs = [r.M_freq for r in results if r.eps_L2 is not None]
        eps = [r.eps_L2 for r in results if r.eps_L2 is not None]
        if mfs:
            ax.semilogy(mfs, eps, markersize=7, **styles.get(label, {}))
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    n_str = f"  ($N_b = {N_fixed}$ fixed)" if N_fixed is not None else ""
    ax.set_xlabel("Number of wavenumber bins $M$", labelpad=5)
    ax.set_ylabel("Relative $L^2$ error\n$\\varepsilon_{L^2}$", labelpad=5)
    ax.legend(framealpha=0.9)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.set_title(f"Convergence: {solver}{n_str}", pad=8)
    plt.tight_layout()
    _save(fig, save_dir, f"{solver.lower()}_sweep_convergence.pdf")
    plt.show()


# =============================================================================
# ユーティリティ
# =============================================================================
def _save(fig, save_dir: str, fname: str) -> None:
    """PDF を保存する。fname が .pdf の場合は EPS も並行して保存する。"""
    if cfg.SAVE_FIGURES:
        os.makedirs(save_dir, exist_ok=True)
        fpath = os.path.join(save_dir, fname)
        fig.savefig(fpath)
        print(f"  [fig] saved → {fpath}")
        # EPS も保存（LaTeX 直接挿入用）
        if fname.endswith(".pdf"):
            eps_path = fpath.replace(".pdf", ".eps")
            fig.savefig(eps_path, format="eps")
            print(f"  [fig] saved → {eps_path}")


def _save_with_bbox(fig, save_dir: str, fname: str) -> None:
    """凡例が図外にある場合も切れないよう bbox_inches='tight' で保存する。PDF と EPS の両方を保存。"""
    if cfg.SAVE_FIGURES:
        os.makedirs(save_dir, exist_ok=True)
        fpath = os.path.join(save_dir, fname)
        fig.savefig(fpath, bbox_inches="tight")
        print(f"  [fig] saved → {fpath}")
        if fname.endswith(".pdf"):
            eps_path = fpath.replace(".pdf", ".eps")
            fig.savefig(eps_path, format="eps", bbox_inches="tight")
            print(f"  [fig] saved → {eps_path}")
