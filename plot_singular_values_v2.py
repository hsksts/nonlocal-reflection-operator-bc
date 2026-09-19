"""
plot_singular_values_v2.py
==========================
F 行列の特異値プロット（論文掲載用）

【実行方法】
  sim_config.py と同じフォルダに置いて F5 で実行する。

【出力】
  results/singular_values_F.pdf  （論文投稿用 300 dpi）
  results/singular_values_F.png  （確認用）

【v2 からの変更点】
  [FIX] F 行列の x 座標を BEM 要素中点に合わせて修正。
        旧: np.linspace(-Nb/2*dx, Nb/2*dx, Nb)  → 端点が ±L/2、間隔 L/(Nb-1)
        新: np.linspace(-L/2+dx/2, L/2-dx/2, Nb) → 間隔 L/Nb（BEM 中点と一致）
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import sim_config as cfg

# =============================================================================
# ★ ユーザー設定
# =============================================================================
M_LIST   = [20, 40, 60, 80]
Nb       = cfg.NB_FIXED
SAVE_DIR = cfg.OUTPUT_DIR

# =============================================================================
# スタイル設定
# =============================================================================
plt.rcParams.update({
    "font.family"    : "serif",
    "font.size"      : 12,
    "axes.labelsize" : 13,
    "axes.titlesize" : 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi"     : 200,
    "savefig.dpi"    : 300,
})

STYLES = {
    20: dict(color="#4393c3", marker="o", linestyle="-",
             markerfacecolor="#4393c3", markersize=5.5, linewidth=1.6),
    40: dict(color="#2166ac", marker="s", linestyle="-",
             markerfacecolor="white", markeredgecolor="#2166ac",
             markeredgewidth=1.4, markersize=6, linewidth=1.8),
    60: dict(color="#d6604d", marker="^", linestyle="--",
             markerfacecolor="#d6604d", markersize=5.5, linewidth=1.6),
    80: dict(color="#b2182b", marker="D", linestyle="--",
             markerfacecolor="white", markeredgecolor="#b2182b",
             markeredgewidth=1.4, markersize=5.5, linewidth=1.6),
}


# =============================================================================
# メイン
# =============================================================================
def plot_singular_values():
    k   = cfg.K
    lam = cfg.LAM
    L   = cfg.REFLECTOR_LENGTH

    # [FIX] BEM 要素中点に合わせた x 座標（間隔 L/Nb、端点は ±(L/2 - L/(2*Nb))）
    dx = L / Nb
    x  = np.linspace(-L/2.0 + dx/2.0, L/2.0 - dx/2.0, Nb)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))

    for M in M_LIST:
        freqs = np.linspace(-1/lam, 1/lam, M)
        F     = np.exp(-2j * np.pi * np.outer(freqs, x)) / np.sqrt(Nb)
        sv    = np.linalg.svd(F, compute_uv=False)
        sv_norm = sv / sv[0]

        st = STYLES.get(M, dict(color="black", marker="x", linestyle="-"))
        ax.semilogy(np.arange(1, len(sv)+1), sv_norm,
                    label=f"$M = {M}$",
                    markevery=max(1, M // 10),
                    **st)

    M_opt = 2 * L / lam
    x_max = max(M_LIST) + 4

    ax.axvline(M_opt, color="gray", linestyle=":", linewidth=1.5,
               label="_nolegend_")

    ax.axvspan(M_opt, x_max, alpha=0.07, color="#d6604d", zorder=0)
    ax.text(M_opt + 1.5, 5e-14,
            "rank-deficient\nregion",
            color="#b2182b", fontsize=9.5, va="bottom", style="italic")

    ax.set_xlim(0, x_max)
    ax.set_ylim(1e-16, 3)
    ax.set_xlabel("Singular value index $i$", labelpad=7)
    ax.set_ylabel("Normalized singular value $\\sigma_i / \\sigma_1$",
                  labelpad=7)
    ax.set_title(
        "Singular values of $\\mathbf{F}$  "
        f"($N_b = {Nb}$,  $f = {cfg.FREQ:.0f}$ Hz,  "
        f"$L = {L:.0f}$ m)",
        pad=10)

    ax.legend(loc="lower left", frameon=True, framealpha=0.95,
              edgecolor="gray", handlelength=2.2)

    ax.grid(True,  which="major", linestyle="--", linewidth=0.6,
            color="gray", alpha=0.45)
    ax.grid(False, which="minor")
    ax.minorticks_off()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    if cfg.SAVE_FIGURES:
        os.makedirs(SAVE_DIR, exist_ok=True)
        for ext in ["pdf", "png"]:
            fpath = os.path.join(SAVE_DIR, f"singular_values_F.{ext}")
            fig.savefig(fpath, bbox_inches="tight",
                        dpi=300 if ext == "png" else None)
            print(f"  [fig] saved → {fpath}")

    plt.show()
    return fig


# =============================================================================
# エントリーポイント（F5 で直接実行）
# =============================================================================
if __name__ == "__main__":
    print(f"[info] Nb={Nb},  f={cfg.FREQ:.0f} Hz,  L={cfg.REFLECTOR_LENGTH} m")
    print(f"[info] 2L/λ ≈ {2*cfg.REFLECTOR_LENGTH/cfg.LAM:.1f}  (optimal M)")
    plot_singular_values()
    print("[Done]")
