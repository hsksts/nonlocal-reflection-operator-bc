# -*- coding: utf-8 -*-
"""
make_fig_case2_L16.py
============
改訂稿の Sec. IV F に足す図（案、新しい図 8。これまでの図 8（周期溝）は図 9 になる）。Case 2（周期スリット）、境界要素法、1500 Hz、反射体の長さ L = 16 m。
反射体の端の寄与が小さい長さで、局所反応モデルと提案法の差を音場の分布として見せる。
  (a) 無限に広がる面の参照解の全音圧 |p|
  (b) 局所反応モデル（開口で 1/Z0、剛な部分で 0）と参照解の複素差の絶対値
  (c) 提案法（伝搬成分のみ。主ベンチマークの作用素）と参照解の複素差の絶対値
  (d) 提案法（スペクトルの台を 3k まで拡張）と参照解の複素差の絶対値

設定は表 II の 16 m の行、表 III の Case 2 と同じ:
  要素数 480（一定要素）、作用素の bin 間隔 2k/800、モード整合法の次数は作用素・参照解とも 8（2026-12-09: 6 から 8 にそろえた）。
  参照解は sec4E_table2_reflector_length/bem_reflector_length/reference_B.py の ref_cont（入射・反射ともエバネッセント成分あり）。
誤差は表と同じ観測格子（81 x 88 点、x in [-2, 2] m、面から 0.05〜3.45 m）で評価する。
図は、同じ範囲をより細かい格子（161 x 136 点）で計算して描く。座標は図 5 と同じく音源を原点とする（反射体は y = -1.5 m）。

色は図 5、図 8 にそろえる: |p| は "Reds"（0〜0.08、図 5 と同じ）、差は "Blues"（3 枚で共通の尺度、10^-3 倍で表示）。

出力: Fig8.eps（投稿用）、Fig8.pdf、Fig8.png、fig8new_values.csv、fig8new_fields.npz
実行 / run:  python make_fig_case2_L16.py            （計算と作図。数分）
             python make_fig_case2_L16.py --draw-only （保存済みの fig8new_fields.npz から作図だけ）
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common")); sys.path.insert(0, os.path.join(HERE, "..", "..", "sec4E_table2_reflector_length", "bem_reflector_length"))
import paper_setup as ps            # noqa: E402
import case2_ext as cx              # noqa: E402
import groove_bem_compare as gc     # noqa: E402

L, NB = 16.0, 480                   # 反射体の長さ [m]、要素数（表 II の 16 m の行と同じ）
P_VMAX = 0.08                       # |p| の尺度（図 5 と同じ）
CMAP_FIELD, CMAP_DIFF = "Reds", "Blues"
DIFF_SCALE = 1e3                    # 差は 10^-3 倍で表示


def grids():
    """誤差の評価用（表と同じ 81 x 88 点）と、作図用（161 x 136 点）の観測格子"""
    ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
    fx, fy = np.linspace(-2, 2, 161), np.linspace(-1.45, 1.95, 136)   # 136 点: 音源（原点）に格子点が乗らないようにする
    return ox, oy, fx, fy


def bt_extended(K, xs, dx, r, order=8):
    """台を r*k にした作用素（物理領域、Z0 を掛けた形）。run_setting_check.py と同じ"""
    cx.NORD = order; dk = 2 * K / 800
    grid, Cr, B = cx.build_B("slit", K, r * (0.999 if r <= 1 else 1.0), dk)
    return (np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)) @ B @ (np.exp(-1j * np.outer(grid, xs)) * dx)


def compute():
    from reference_B import ref_cont
    ox, oy, fx, fy = grids()
    pts = np.c_[[a.ravel() for a in np.meshgrid(ox, oy)]].T
    fpts = np.c_[[a.ravel() for a in np.meshgrid(fx, fy)]].T
    q = ps.Problem(L=L); K = q.k; ps._set_k(q)
    # ---- 参照解（無限に広がる面）----
    ref = ref_cont(q, ox, oy, True, True, nord=8).ravel(); print("reference (81 x 88) done", flush=True)
    ref_f = ref_cont(q, fx, fy, True, True, nord=8).ravel(); print("reference (161 x 136) done", flush=True)
    # ---- 境界要素法 ----
    m = ps.OpenSegment(L, NB); xs = m.mid[:, 0]
    Gm, Hm = gc.influence(m, m.mid, self_term=True)
    A0 = 0.5 * np.eye(NB) + Hm; pin = gc.p_inc(m.mid)
    ops = {}
    # 局所反応モデル: 開口（x mod T < aT）で正規化アドミタンス 1、剛な部分で 0（有限要素法の検討 sec4E_table2_reflector_length/fem_reflector_length と同じ規則）
    ops["local"] = np.diag(np.where(np.mod(xs, ps.T_SLIT) < ps.A_SLIT * ps.T_SLIT - 1e-9, 1.0, 0.0)).astype(complex)
    # 提案法、伝搬成分のみ: 主ベンチマークの作用素（[-k, k] の一様格子、M = 800、次数 6）
    ps.N_ORD = 8; Cr, g = ps.cr_case2(q, 800); ops["prop"] = gc.build_Bt(Cr, g, xs)
    # 提案法、台を 3k まで拡張
    ops["3k"] = bt_extended(K, xs, L / NB, 3.0)
    out, rows = {}, ["model,relative_L2_error_percent_81x88,relative_L2_error_percent_161x136"]
    for name, Bt in ops.items():
        p = np.linalg.solve(A0 - 1j * K * Gm @ Bt, pin)
        e = ps.rel(gc.field(m, p, Bt, pts), ref)
        out[name] = gc.field(m, p, Bt, fpts); ef = ps.rel(out[name], ref_f)
        rows.append(f"{name},{e:.2f},{ef:.2f}"); print(rows[-1], flush=True)
    open(os.path.join(HERE, "fig8new_values.csv"), "w").write("\n".join(rows) + "\n")
    np.savez_compressed(os.path.join(HERE, "fig8new_fields.npz"), fx=fx, fy=fy, ref=ref_f, p_local=out["local"], p_prop=out["prop"], p_3k=out["3k"])


def draw():
    d = np.load(os.path.join(HERE, "fig8new_fields.npz"))
    fx, fy = d["fx"], d["fy"]; shp = (len(fy), len(fx)); ref = d["ref"]
    diffs = [np.abs(d[k] - ref) for k in ("p_local", "p_prop", "p_3k")]
    # 表題に書く誤差は、表 II・表 III と同じ観測格子（81 x 88 点）での値（fig8new_values.csv の 2 列目）
    err = [float(l.split(",")[1]) for l in open(os.path.join(HERE, "fig8new_values.csv")).read().split()[1:4]]
    d_vmax = float(np.percentile(diffs[0], 99))                 # 差の共通の尺度: (b) の 99 パーセンタイル
    print("difference scale (x1e-3): %.2f   max of (b),(c),(d) (x1e-3): %s" % (d_vmax * DIFF_SCALE, [round(float(x.max()) * DIFF_SCALE, 2) for x in diffs]))
    plt.rcParams.update({"font.size": 8, "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.0, 1.95))
    B0, H0, W0, CBW = 0.20, 0.66, 0.166, 0.010
    x_a = 0.058; x_cb1 = x_a + W0 + 0.006; x_b = x_cb1 + CBW + 0.082; x_c = x_b + W0 + 0.022; x_d = x_c + W0 + 0.022; x_cb2 = x_d + W0 + 0.006
    axs = [fig.add_axes([x, B0, W0, H0]) for x in (x_a, x_b, x_c, x_d)]
    ext = [fx[0], fx[-1], fy[0], fy[-1]]
    items = [(np.abs(ref), "(a) $|p|$, reference", CMAP_FIELD, P_VMAX),
             (diffs[0] * DIFF_SCALE, "(b) local, %.1f%%" % err[0], CMAP_DIFF, d_vmax * DIFF_SCALE),
             (diffs[1] * DIFF_SCALE, "(c) propagating only, %.1f%%" % err[1], CMAP_DIFF, d_vmax * DIFF_SCALE),
             (diffs[2] * DIFF_SCALE, "(d) $k_{\\max}=3k$, %.1f%%" % err[2], CMAP_DIFF, d_vmax * DIFF_SCALE)]
    ims = []
    for a, (f, t, cm, vm) in zip(axs, items):
        ims.append(a.imshow(f.reshape(shp), origin="lower", extent=ext, cmap=cm, vmin=0, vmax=vm, aspect="auto", rasterized=True))
        a.set_title(t, fontsize=8, pad=3); a.set_xlabel("$x$ (m)", labelpad=1); a.set_xticks([-2, -1, 0, 1, 2])
    axs[0].set_ylabel("$y$ (m)", labelpad=2)
    for a in axs[1:]:
        a.tick_params(labelleft=False)
    for im, x, lab, nb in [(ims[0], x_cb1, "$|p|$", 4), (ims[3], x_cb2, r"$|p-p_{\mathrm{ref}}|\ (\times 10^{-3})$", 5)]:
        cax = fig.add_axes([x, B0, CBW, H0]); cb = fig.colorbar(im, cax=cax); cb.set_label(lab, fontsize=8, labelpad=2)
        cb.locator = ticker.MaxNLocator(nbins=nb); cb.update_ticks(); cb.ax.tick_params(labelsize=7, length=2)
    for e in ["eps", "pdf", "png"]:
        fig.savefig(os.path.join(HERE, "Fig8." + e), dpi=300)
    plt.close(fig)


def draw_single_column():
    """1 段の幅（3.37 in）の版。差の 3 枚だけを並べる（参照解の |p| は図 5(a) とほぼ同じ模様なので省く）。
    縮小せずにそのまま 1 段の幅で使う前提で、文字は 7 pt。縦横比は実寸どおり。出力: Fig8_single.eps / .pdf / .png"""
    d = np.load(os.path.join(HERE, "fig8new_fields.npz"))
    fx, fy = d["fx"], d["fy"]; shp = (len(fy), len(fx)); ref = d["ref"]
    diffs = [np.abs(d[k] - ref) for k in ("p_local", "p_prop", "p_3k")]
    err = [float(l.split(",")[1]) for l in open(os.path.join(HERE, "fig8new_values.csv")).read().split()[1:4]]
    d_vmax = float(np.percentile(diffs[0], 99))                 # 差の共通の尺度: (a) の 99 パーセンタイル
    plt.rcParams.update({"font.size": 7, "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})
    # 縦横比は図 5 と同じく実寸どおり（横 4 m : 縦 3.4 m）にする
    FW, FH = 3.37, 1.20
    W0, CBW, GAP = 0.235, 0.016, 0.030
    H0 = W0 * FW * (3.4 / 4.0) / FH; B0 = 0.245
    fig = plt.figure(figsize=(FW, FH))
    xs0 = [0.100 + i * (W0 + GAP) for i in range(3)]; x_cb = xs0[2] + W0 + 0.012
    axs = [fig.add_axes([x, B0, W0, H0]) for x in xs0]
    ext = [fx[0], fx[-1], fy[0], fy[-1]]
    titles = ["(a) local\n%.1f%%" % err[0], "(b) propagating only\n%.1f%%" % err[1], "(c) $k_{\\max}=3k$\n%.1f%%" % err[2]]
    for a, f, t in zip(axs, diffs, titles):
        im = a.imshow(f.reshape(shp) * DIFF_SCALE, origin="lower", extent=ext, cmap=CMAP_DIFF, vmin=0, vmax=d_vmax * DIFF_SCALE, aspect="auto", rasterized=True)
        a.set_title(t, fontsize=7, pad=2, linespacing=0.95); a.set_xlabel("$x$ (m)", labelpad=1); a.set_xticks([-2, -1, 0, 1, 2]); a.set_xticklabels(["$-2$", "", "0", "", "2"]); a.set_yticks([-1, 0, 1])
        a.tick_params(length=2, pad=1.5)
    axs[0].set_ylabel("$y$ (m)", labelpad=1)
    for a in axs[1:]:
        a.tick_params(labelleft=False)
    cax = fig.add_axes([x_cb, B0, CBW, H0]); cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$|p-p_{\mathrm{ref}}|\ (\times 10^{-3})$", fontsize=7, labelpad=2)
    cb.locator = ticker.MaxNLocator(nbins=4); cb.update_ticks(); cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    for e in ["eps", "pdf", "png"]:
        fig.savefig(os.path.join(HERE, "Fig8_single." + e), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    if "--draw-only" not in sys.argv:
        compute()
    draw()
    draw_single_column()
