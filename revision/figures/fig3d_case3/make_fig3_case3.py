# -*- coding: utf-8 -*-
"""図 3 の試作（2026-12-16）：Case 3（周期溝）の C_r を図 3 に載せる 2 案。
  案A: (a)(b)(c) は今のまま。(d) を「Case 3 の C_r（台 3k）を薄く載せ、ブロックの線を濃く引く」に差し替える。
  案B: 案A に加えて、(c)（対角成分の図）を Case 3 の C_r（伝搬成分）に差し替える。
出力: Fig3c_case3.(pdf|eps|png)、Fig3d_case3.(pdf|eps|png)、Cr_case3_for_fig3.npz
寸法と字体は図 3(a)-(c) に合わせる（162.72 x 152.64 pt、STIX、Reds、0〜1）。
C_r は common/evanescent_extension_test.build_ext（モード整合、|n| <= 8）で作る。表示用の格子は図 3(a)(b) と同じ刻み（2k/40）。
実行: python make_fig3_case3.py   （common の groove_mode_matching.py などと同じフォルダに置くか、パスを通す）
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
import groove_mode_matching as gm
import evanescent_extension_test as ev

K = gm.K
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 12, "pdf.fonttype": 3})
SIZE = (162.72 / 72, 152.64 / 72)
DK = 2 * K / 40

# ---- C_r（伝搬成分のみ、台 3k）
gP, CP, _ = ev.build_ext(0.999 * K, DK)
gE, CE, _ = ev.build_ext(3.0 * K, DK)
np.savez(os.path.join(HERE, "Cr_case3_for_fig3.npz"), grid_prop=gP, Cr_prop=CP, grid_ext=gE, Cr_ext=CE, k=K)
print("propagating: M =", len(gP), " max|C_r| =", round(float(np.abs(CP).max()), 3))
print("support 3k : M =", len(gE), " max|C_r| =", round(float(np.abs(CE).max()), 3),
      " max in P->P block =", round(float(np.abs(CE[np.ix_(np.abs(gE) < K, np.abs(gE) < K)]).max()), 3))

# ---- (c) 案B: Case 3 の |C_r|（伝搬成分）。図 3(a)(b) と同じ体裁（色の上限 1 を超える成分は上限の色。目盛りの矢印で示す）
fig = plt.figure(figsize=SIZE)
ax = fig.add_axes([0.20, 0.276, 0.553, 0.587])
im = ax.imshow(np.abs(CP), cmap="Reds", vmin=0, vmax=1, extent=[-K, K, K, -K], interpolation="nearest", aspect="auto")
ax.set_xlabel(r"Incident $k_{\Gamma}'$ (rad/m)", fontsize=9, labelpad=2); ax.set_ylabel(r"Reflected $k_{\Gamma}$ (rad/m)", fontsize=9, labelpad=0)
ax.set_xticks([-20, 0, 20]); ax.set_yticks([-20, 0, 20]); ax.tick_params(length=3, labelsize=9)
cax = fig.add_axes([0.775, 0.19, 0.04, 0.76]); cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1.0], extend="max", extendfrac=0.05)
cb.set_label(r"$|C_{\mathrm{r}}|$", fontsize=9, labelpad=1); cb.ax.tick_params(labelsize=9, length=3)
for e in ("pdf", "eps", "png"):
    fig.savefig(os.path.join(HERE, "Fig3c_case3." + e), dpi=300)
plt.close(fig)

# ---- (d) 案A・案B: Case 3 の |C_r|（台 3k）を薄く、ブロックの線を濃く
fig = plt.figure(figsize=SIZE)
ax = fig.add_axes([0.33, 0.27, 0.52, 0.52 * 162.72 / 152.64])
r = 3.0
A = np.clip(np.abs(CE), 0, 1)
# 表示のためだけに線を太らせる（119 x 119 の成分は 1 マスが約 1 pt で、そのままでは見えにくい）: 3 x 3 の最大値
Ap = np.pad(A, 1); A3 = np.max([Ap[i:i + A.shape[0], j:j + A.shape[1]] for i in range(3) for j in range(3)], axis=0)
# 薄い色は、透明度を使わずに白と混ぜて作る（EPS は透明度を扱えないため）
RGB = 1.0 - 0.55 * (1.0 - plt.get_cmap("Reds")(A3)[..., :3])
ax.imshow(RGB, extent=[-r, r, r, -r], interpolation="nearest")
for v in (-1, 1):
    ax.axvline(v, color="0.1", lw=1.2, ls="--"); ax.axhline(v, color="0.1", lw=1.2, ls="--")
lab = {(0, 0): r"P$\to$P", (-2, 0): r"E$\to$P", (2, 0): r"E$\to$P", (0, -2): r"P$\to$E", (0, 2): r"P$\to$E",
       (-2, -2): r"E$\to$E", (2, -2): r"E$\to$E", (-2, 2): r"E$\to$E", (2, 2): r"E$\to$E"}
for (x, y), t in lab.items():
    ax.text(x, y, t, ha="center", va="center", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none"))
ax.set_xlim(-r, r); ax.set_ylim(r, -r)
tl = [r"$-k_{\max}$", r"$-k$", r"$k$", r"$k_{\max}$"]
ax.set_xticks([-3, -1, 1, 3]); ax.set_xticklabels(tl, fontsize=9)
ax.set_yticks([-3, -1, 1, 3]); ax.set_yticklabels(tl, fontsize=9)
ax.set_xlabel(r"Incident $k_{\Gamma}'$", fontsize=9, labelpad=2); ax.set_ylabel(r"Reflected $k_{\Gamma}$", fontsize=9, labelpad=-2)
ax.tick_params(length=3)
for e in ("pdf", "eps", "png"):
    fig.savefig(os.path.join(HERE, "Fig3d_case3." + e), dpi=300)
plt.close(fig)
print("saved")
