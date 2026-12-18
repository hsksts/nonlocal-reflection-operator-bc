# -*- coding: utf-8 -*-
"""
make_fig8_fig9_bem_fem.py
=========================
改訂稿の図 8（Case 2、周期スリット、反射体 16 m）と図 9（Case 3、周期溝、反射体 4 m）を、
境界要素法と有限要素法の 2 段で描く（2026-12-08）。どちらも 1500 Hz。図 8 は 1 段の幅（3.37 in）、図 9 は 2 段ぶち抜きの幅（7.0 in）。
第 2 版（2026-12-08）: 図 9 に音圧の絶対値の段を加え（図 5 に近い並べ方）、各パネルの下端に対象の面の形を描く。
第 1 版（差の分布だけ、2 段 x 3 列）は v1_diff_only/ に保存。

  上段 (a)-(c): 境界要素法     下段 (d)-(f): 有限要素法
  図 8 の横の並び: 局所反応モデル / 提案法（伝搬成分のみ） / 提案法（台 3k）
  図 9 の横の並び: 局所反応モデル（溝の開口部に閉じた管のアドミタンス） / 提案法（伝搬成分のみ） / 提案法（台 3k）
  第 3 版（2026-12-08）: 図 9 の 1 列目を「溝を無視」から局所反応モデルに変更（sec4G_table3_case3 の run_local_groove_*.py）。第 2 版は v2_grooves_ignored/ に保存。
  各パネルは、参照解との複素差の絶対値 |p - p_ref|（1 枚の図の 6 枚で共通の色の尺度）。
  パネルの題の百分率は、観測領域での相対 L2 誤差。

参照解 / references
  図 8: 無限に広がる面に対するモード整合法の解（境界要素法・有限要素法とも同じ）
  図 9: 溝の形状をメッシュで表したモデル（境界要素法は境界要素法、有限要素法は有限要素法のもの）

入力 / inputs
  図 8 境界要素法: ../fig8_bem_fields_order8/fig8new_fields_order8.npz、fig8new_values_order8.csv（fig8_make_fig_case2_L16_order8.py の出力、161 x 136 点。
                   打ち切り次数 8。整理前は次数 6 の旧版 42_fig_case2_L16 を読んでいた。81 x 88 点での誤差は同じ）
  図 8 有限要素法: ../../sec4E_table2_reflector_length/fem_reflector_length/field_<条件>_L16_h0.004.npy、references_L16.npz、fem_length.csv（Windows PC、要素寸法 4 mm、81 x 88 点）
  図 9 境界要素法: このスクリプトで計算（groove_bem_compare.py。参照は溝を 2.5 mm の要素でメッシュ化した 3600 要素、
                   平らなモデルは 820 要素。表 III の Case 3 と同じ設定）→ fig9_bem_fields.npz
  図 9 有限要素法: ../../sec4G_table3_case3/fem_groove_fields_h0.005.npz、fem_groove.csv（Windows PC、要素寸法 5 mm、81 x 88 点）

出力 / outputs: Fig8.eps / .pdf / .png、Fig9.eps / .pdf / .png、fig9_bem_fields.npz、fig8_fig9_values.csv
実行 / run:  python make_fig8_fig9_bem_fem.py              （図 9 の境界要素法の計算と作図。数分）
             python make_fig8_fig9_bem_fem.py --draw-only  （保存済みのデータから作図だけ）
"""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REV, "common"))

DIFF_SCALE = 1e3                    # 差は 10^-3 倍で表示
CMAP_DIFF = "Blues"                 # 図 5 の差の図と同じ配色
EXT = [-2.0, 2.0, -1.45, 1.95]      # 表示範囲（図 5 と同じ座標。音源が原点、反射体は y = -1.5 m）
FEM_SHAPE = (88, 81)                # 有限要素法の観測格子（y 88 点 x x 81 点）


def compute_fig9_bem():
    """図 9 の境界要素法の音場。誤差は表 III と同じ観測格子（81 x 86 点）、作図は 161 x 136 点"""
    import groove_bem_compare as gc
    import evanescent_extension_test as ev
    XX, YY = np.meshgrid(gc.OBS_X, gc.OBS_Y); pts = np.c_[XX.ravel(), YY.ravel()]
    fx, fy = np.linspace(-2, 2, 161), np.linspace(-1.45, 1.95, 136)
    FX, FY = np.meshgrid(fx, fy); fpts = np.c_[FX.ravel(), FY.ravel()]
    # 参照: 溝の形状をメッシュ化（要素寸法 2.5 mm、3600 要素。表 III の Case 3 の参照 case3_step2_fields.npz の pA と同じ）
    mA = gc.Mesh(gc.slab_vertices(True), 0.0025); pa, _ = gc.solve(mA)
    ref, ref_f = gc.field(mA, pa, None, pts), gc.field(mA, pa, None, fpts)
    print("reference elements:", mA.n, flush=True)
    # 平らなスラブ（要素寸法 10 mm）: 剛（溝を無視）、提案法（伝搬成分のみ、台 3k）
    mB = gc.Mesh(gc.slab_vertices(False), 0.01); xs = mB.mid[mB.top, 0]; dk = 2 * gc.K / 400
    print("flat-model elements:", mB.n, flush=True)
    out, err = {}, {}
    p, _ = gc.solve(mB); out["rigid"] = gc.field(mB, p, None, fpts); err["rigid"] = gc.rel(gc.field(mB, p, None, pts), ref) * 100
    for name, r in [("prop", 0.999), ("3k", 3.0)]:
        grid, Cr, B = ev.build_ext(r * gc.K, dk)
        p, Bf = gc.solve(mB, ev.to_physical(B, grid, xs))
        out[name] = gc.field(mB, p, Bf, fpts); err[name] = gc.rel(gc.field(mB, p, Bf, pts), ref) * 100
    for k in ("rigid", "prop", "3k"):
        print("fig9 BEM %-6s error = %.2f %%" % (k, err[k]), flush=True)
    np.savez_compressed(os.path.join(HERE, "fig9_bem_fields.npz"), fx=fx, fy=fy, ref=ref_f,
                        p_rigid=out["rigid"], p_prop=out["prop"], p_3k=out["3k"],
                        err=np.array([err["rigid"], err["prop"], err["3k"]]))


def load_fig8():
    """図 8 の 6 枚（差の絶対値）と誤差。戻り値: [(差, 形, 誤差%)] x 6"""
    d = np.load(os.path.join(REV, "figures", "fig8_bem_fields_order8", "fig8new_fields_order8.npz")); bshp = (len(d["fy"]), len(d["fx"]))
    berr = [float(l.split(",")[1]) for l in open(os.path.join(REV, "figures", "fig8_bem_fields_order8", "fig8new_values_order8.csv")).read().split()[1:4]]
    items = [(np.abs(d[k] - d["ref"]).reshape(bshp), e) for k, e in zip(("p_local", "p_prop", "p_3k"), berr)]
    fem = os.path.join(REV, "sec4E_table2_reflector_length", "fem_reflector_length"); ref = np.load(os.path.join(fem, "references_L16.npz"))["case2_inf"].ravel()
    # 有限要素法の誤差は fem_length.csv の値（L = 16 m、要素寸法 4 mm）
    ferr = {}
    for row in csv.DictReader(open(os.path.join(fem, "fem_length.csv"))):
        if float(row["L_m"]) == 16 and abs(float(row["h_m"]) - 0.004) < 1e-9:
            ferr[row["model"]] = float(row["error_vs_infinite_percent"])
    for m in ("case2_local", "case2_prop", "case2_3k"):
        p = np.load(os.path.join(fem, "field_%s_L16_h0.004.npy" % m)).ravel()
        items.append((np.abs(p - ref).reshape(FEM_SHAPE), ferr[m]))
    return items, ferr.get("case1")


def load_fig9():
    d = np.load(os.path.join(HERE, "fig9_bem_fields.npz")); bshp = (len(d["fy"]), len(d["fx"]))
    loc = np.load(os.path.join(REV, "sec4G_table3_case3", "local_groove_bem_fields.npz"))     # 局所反応モデル（溝の開口部に閉じた管のアドミタンス）
    items = [(np.abs(loc["p_local"] - d["ref"]).reshape(bshp), float(loc["err"]))]
    items += [(np.abs(d[k] - d["ref"]).reshape(bshp), float(e)) for k, e in zip(("p_prop", "p_3k"), d["err"][1:])]
    f = np.load(os.path.join(REV, "sec4G_table3_case3", "fem_groove_fields_h0.005.npz"))
    # 有限要素法の誤差は fem_groove.csv の値（要素寸法 5 mm、全域）
    ferr = [float(l.split(",")[2]) for l in open(os.path.join(REV, "sec4G_table3_case3", "fem_groove.csv")).read().splitlines()
            if l.startswith("0.005,") and "vs geometry-resolved" in l]
    floc = np.load(os.path.join(REV, "sec4G_table3_case3", "local_groove_fem_field_h0.005.npy"))
    eloc = float(open(os.path.join(REV, "sec4G_table3_case3", "local_groove_fem.csv")).read().splitlines()[1].split(",")[4])
    items.append((np.abs(np.ravel(floc) - np.ravel(f["geometry"])).reshape(FEM_SHAPE), eloc))
    for k, e in zip(("prop", "ext3k"), ferr[1:]):
        items.append((np.abs(f[k] - f["geometry"]).reshape(FEM_SHAPE), e))
    return items


def pct(e):
    """誤差の表記: 10% 以上は整数、それ未満は小数 1 桁。図 4・図 5 に合わせて ε = ...% の形（2026-12-08）"""
    s = ("%.0f" % e) if e >= 9.95 else ("%.1f" % e)
    return r"$\varepsilon=%s\%%$" % s          # 図 4・図 5 と同じ書き方（ε = 6.8% の形）


Y_SURF = -1.5      # 反射体の上面（参照面 Γ）の y 座標 [m]
Y_LOW = -1.75      # 面の形を描くために、表示範囲を下へ広げる
T_PER = 0.20       # スリット・溝の周期 [m]


def draw_surface(a, kind):
    """パネルの下端に、対象の面の形を描く（6 枚とも同じ。モデルの形ではなく、実際の面）。
    slit  : 剛な部分を太い線分、開口部をすき間で描く（x mod T が [0.1, 0.2) の部分が剛。実寸）
    groove: 溝を櫛の歯の形で描く（周期 0.2 m、幅 0.1 m は実寸。深さ 0.02 m は見えないので誇張して描く）"""
    a.set_ylim(Y_LOW, EXT[3])
    n0 = int(np.floor(EXT[0] / T_PER)) - 1; n1 = int(np.ceil(EXT[1] / T_PER)) + 1
    if kind == "slit":
        for n in range(n0, n1):
            a.plot([n * T_PER + 0.10, n * T_PER + 0.20], [Y_SURF - 0.04, Y_SURF - 0.04], color="k", lw=1.3, solid_capstyle="butt", clip_on=True)
    else:
        a.fill_between([EXT[0], EXT[1]], Y_LOW, Y_SURF, color="0.25", lw=0)          # 剛な板
        for n in range(n0, n1):                                                     # 溝（各周期の中央、幅 0.1 m）
            xa = n * T_PER + 0.05
            a.fill_between([xa, xa + 0.10], Y_SURF - 0.16, Y_SURF, color="w", lw=0)
    a.set_xlim(EXT[0], EXT[1])


def draw(items, col_titles, vmax, fname, surface):
    """図 8: 2 段 x 3 列、1 段の幅。縦横比は実寸どおり。文字は 7 pt"""
    plt.rcParams.update({"font.size": 7, "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})
    FW, FH = 3.37, 2.28
    W0, CBW, GAP = 0.220, 0.016, 0.030
    H0 = W0 * FW * ((EXT[3] - Y_LOW) / 4.0) / FH; B_low = 0.130; VGAP = 0.100
    xs0 = [0.165 + i * (W0 + GAP) for i in range(3)]; x_cb = xs0[2] + W0 + 0.012
    ys0 = [B_low + H0 + VGAP, B_low]
    fig = plt.figure(figsize=(FW, FH))
    letters = "abcdef"; im = None
    for r in range(2):
        for c in range(3):
            f, e = items[3 * r + c]
            a = fig.add_axes([xs0[c], ys0[r], W0, H0])
            im = a.imshow(f * DIFF_SCALE, origin="lower", extent=EXT, cmap=CMAP_DIFF, vmin=0, vmax=vmax * DIFF_SCALE, aspect="auto", rasterized=True)
            draw_surface(a, surface)
            t = "(%s) %s" % (letters[3 * r + c], pct(e))
            if r == 0:
                t = col_titles[c] + "\n" + t
            a.set_title(t, fontsize=7, pad=2, linespacing=1.0)
            a.set_xticks([-2, -1, 0, 1, 2]); a.set_yticks([-1, 0, 1]); a.tick_params(length=2, pad=1.5)
            if r == 1:
                a.set_xticklabels(["$-2$", "", "0", "", "2"]); a.set_xlabel("$x$ (m)", labelpad=1)
                tl = a.get_xticklabels(); tl[0].set_ha("left"); tl[-1].set_ha("right")     # 隣のパネルの目盛りの数字と重ならないようにする
            else:
                a.tick_params(labelbottom=False)
            if c == 0:
                a.set_ylabel("$y$ (m)", labelpad=1)
                a.text(-0.50, 0.5, "BEM" if r == 0 else "FEM", transform=a.transAxes, rotation=90, va="center", ha="center", fontsize=7)
            else:
                a.tick_params(labelleft=False)
    cax = fig.add_axes([x_cb, ys0[1], CBW, ys0[0] + H0 - ys0[1]]); cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$|p-p_{\mathrm{ref}}|\ (\times 10^{-3})$", fontsize=7, labelpad=2)
    cb.locator = ticker.MaxNLocator(nbins=5); cb.update_ticks(); cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    for ext in ["eps", "pdf", "png"]:
        fig.savefig(os.path.join(HERE, fname + "." + ext), dpi=400)
    plt.close(fig)


def load_fig9_abs():
    """図 9 の上段（音圧の絶対値）: 参照解（境界要素法、溝をメッシュ化）と、境界要素法・有限要素法の 3 モデル"""
    d = np.load(os.path.join(HERE, "fig9_bem_fields.npz")); bshp = (len(d["fy"]), len(d["fx"]))
    f = np.load(os.path.join(REV, "sec4G_table3_case3", "fem_groove_fields_h0.005.npz"))
    loc = np.load(os.path.join(REV, "sec4G_table3_case3", "local_groove_bem_fields.npz"))
    floc = np.load(os.path.join(REV, "sec4G_table3_case3", "local_groove_fem_field_h0.005.npy"))
    out = [np.abs(d["ref"]).reshape(bshp), np.abs(loc["p_local"]).reshape(bshp)] + [np.abs(d[k]).reshape(bshp) for k in ("p_prop", "p_3k")]
    out += [np.abs(np.ravel(floc)).reshape(FEM_SHAPE)] + [np.abs(f[k]).reshape(FEM_SHAPE) for k in ("prop", "ext3k")]
    return out


def draw_fig9(pabs, items, vmax_abs, vmax, fname):
    """図 9: 図 5 に近い並べ方。上段 |p|（参照解 + 境界要素法 3 モデル + 有限要素法 3 モデル）、下段 参照解との差。
    2 段ぶち抜きの幅（7.0 in）。縦横比は実寸どおり。文字は 7 pt"""
    plt.rcParams.update({"font.size": 7, "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})
    FW, FH = 7.0, 2.56
    W0, GAP, GGAP, CBW = 0.1085, 0.0085, 0.020, 0.008
    H0 = W0 * FW * ((EXT[3] - Y_LOW) / 4.0) / FH
    x = 0.058; xs0 = []
    for c in range(7):
        xs0.append(x); x += W0 + (GGAP if c in (0, 3) else GAP)
    x_cb = xs0[6] + W0 + 0.008
    y_top = 0.500; y_bot = 0.128
    fig = plt.figure(figsize=(FW, FH))
    models = ["Local\n", "Propagating\nonly", "$k_{\\max}=3k$\n"]
    tops = ["(a) Reference\n(grooves meshed)"] + ["(%s) %s" % ("bcdefg"[i], models[i % 3]) for i in range(6)]
    im1 = im2 = None
    for c in range(7):
        a = fig.add_axes([xs0[c], y_top, W0, H0])
        im1 = a.imshow(pabs[c], origin="lower", extent=EXT, cmap="Reds", vmin=0, vmax=vmax_abs, aspect="auto", rasterized=True)
        a.plot(0, 0, marker="*", color="k", ms=3.5, mew=0)                          # 音源
        draw_surface(a, "groove")
        a.set_title(tops[c], fontsize=7, pad=3.5, linespacing=1.0)
        a.set_xticks([-2, -1, 0, 1, 2]); a.set_yticks([-1, 0, 1]); a.tick_params(length=2, pad=1.5, labelbottom=False)
        if c == 0:
            a.set_ylabel("$y$ (m)", labelpad=1)
            a.set_xticklabels(["$-2$", "", "0", "", "2"]); a.tick_params(labelbottom=True); a.set_xlabel("$x$ (m)", labelpad=1)
        else:
            a.tick_params(labelleft=False)
        if c >= 1:
            f, e = items[c - 1]
            b = fig.add_axes([xs0[c], y_bot, W0, H0])
            im2 = b.imshow(f * DIFF_SCALE, origin="lower", extent=EXT, cmap=CMAP_DIFF, vmin=0, vmax=vmax * DIFF_SCALE, aspect="auto", rasterized=True)
            draw_surface(b, "groove")
            b.set_title("(%s) %s" % ("hijklm"[c - 1], pct(e)), fontsize=7, pad=2)
            b.set_xticks([-2, -1, 0, 1, 2]); b.set_yticks([-1, 0, 1]); b.tick_params(length=2, pad=1.5)
            b.set_xticklabels(["$-2$", "", "0", "", "2"]); b.set_xlabel("$x$ (m)", labelpad=1)
            tl = b.get_xticklabels(); tl[0].set_ha("left"); tl[-1].set_ha("right")
            if c == 1:
                b.set_ylabel("$y$ (m)", labelpad=1)
            else:
                b.tick_params(labelleft=False)
    # 解法の見出し（境界要素法: 2〜4 列目、有限要素法: 5〜7 列目）
    y_head = y_top + H0 + 0.118
    for c0, lab in [(1, "BEM"), (4, "FEM")]:
        xa, xb = xs0[c0], xs0[c0 + 2] + W0
        fig.text(0.5 * (xa + xb), y_head + 0.012, lab, ha="center", va="bottom", fontsize=7)
        fig.add_artist(plt.Line2D([xa, xb], [y_head, y_head], color="k", lw=0.5))
    fig.text(xs0[0] + 0.5 * W0, y_bot + 0.5 * H0, "$|p-p_{\\mathrm{ref}}|$\n(difference)", ha="center", va="center", fontsize=7)
    cax1 = fig.add_axes([x_cb, y_top, CBW, H0]); cb1 = fig.colorbar(im1, cax=cax1); cb1.set_label("$|p|$", fontsize=7, labelpad=2)
    cax2 = fig.add_axes([x_cb, y_bot, CBW, H0]); cb2 = fig.colorbar(im2, cax=cax2); cb2.set_label(r"$|p-p_{\mathrm{ref}}|\ (\times 10^{-3})$", fontsize=7, labelpad=2)
    for cb in (cb1, cb2):
        cb.locator = ticker.MaxNLocator(nbins=5); cb.update_ticks(); cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    for ext in ["eps", "pdf", "png"]:
        fig.savefig(os.path.join(HERE, fname + "." + ext), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    if "--draw-only" not in sys.argv:
        compute_fig9_bem()
    # Methods:
    # 1. 1500 Hz, two-dimensional; reflector length 16 m (Fig. 8, periodic slits) and 4 m (Fig. 9, periodic rigid grooves).
    # 2. Fig. 8 reference: mode-matching solution for the infinite surface. Fig. 9 reference: model with the grooves meshed (BEM for the BEM row, FEM for the FEM row).
    # 3. Each panel shows |p - p_ref| over the observation region; the six panels of one figure share one color scale (99th percentile of the first BEM panel).
    # 6. Fig. 9 also shows |p| of the reference and of the six models (top row, color scale 0 to 0.08 as in Fig. 5). The strip at the bottom of each panel sketches the surface (slits to scale; groove depth exaggerated).
    # 4. Columns: locally reacting model (Fig. 8) or grooves ignored (Fig. 9); proposed operator with propagating components only; proposed operator with k_max = 3k.
    # 5. Percentages are relative L2 errors over the observation region (BEM: table grid; FEM: values stored by the FEM runs, element size 4 mm for Fig. 8 and 5 mm for Fig. 9).
    it8, case1_fem = load_fig8(); it9 = load_fig9()
    v8 = float(np.percentile(it8[0][0], 99)); v9 = float(np.percentile(it9[0][0], 99))
    draw(it8, ["Local", "Propagating only", "$k_{\\max}=3k$"], v8, "Fig8", "slit")
    draw_fig9(load_fig9_abs(), it9, 0.08, v9, "Fig9")
    rows = [("figure", "panel", "solver", "model", "relative_L2_error_percent")]
    for fig_name, its, names in [("Fig8", it8, ["local", "propagating only", "support 3k"]), ("Fig9", it9, ["local (closed-tube admittance on the groove openings)", "propagating only", "support 3k"])]:
        for i, (f, e) in enumerate(its):
            rows.append((fig_name, "abcdef"[i], "BEM" if i < 3 else "FEM", names[i % 3], "%.2f" % e))
    rows.append(("Fig8", "-", "FEM", "rigid surface on the same mesh (Case 1, 4 mm)", "%.2f" % case1_fem))
    csv.writer(open(os.path.join(HERE, "fig8_fig9_values.csv"), "w", newline="")).writerows(rows)
    print("color scale (x1e-3): Fig8 %.2f, Fig9 %.2f" % (v8 * 1e3, v9 * 1e3))
    for r in rows[1:]:
        print(*r)
