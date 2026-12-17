# -*- coding: utf-8 -*-
"""
groove_infinite_reference.py
============================
査読対応 Case 3 候補・段階3:
無限に続く周期溝の参照解（モードマッチング＋平面波合成）を作り、
「組み込みの誤差」と「有限個の溝列を無限周期の C_r で表すことによる差」を分離する。
Step 3: infinite-periodic reference (mode matching + plane-wave synthesis) to separate
the embedding error from the finite-array model error.

線音源の平面波展開 / plane-wave expansion of the line source（時間規約 exp(-i omega t)）:
  (i/4) H0(k r) = (i / 4 pi) int exp(i k_G (x - x_s) + i k_p |y - y_s|) / k_p dk_G
参照面 Γ を y = 0、音源高さ y_s として、反射場は
  p_r(x, y) = (i / 4 pi) int [exp(i k_p y_s) / k_p] sum_n R_n(k_G) exp(i k_Gn x + i k_pn y) dk_G
伝搬する入射成分（k_G = k sin(theta)）に加えて、エバネッセントな入射成分（|k_G| > k）も積分する。
|k_G| が k に近い成分は減衰が遅く、音源高さ 1.5 m（6.5 波長）でも数%の寄与がある。

実行 / run:  python groove_infinite_reference.py
  （groove_mode_matching.py, groove_bem_compare.py, case3_step2_fields.npz と同じフォルダ）
"""
import os
import numpy as np
from scipy.special import hankel1
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import groove_mode_matching as gm
import groove_bem_compare as gc

K, LAM, T, W, H = gm.K, gm.LAM, gm.T, gm.W, gm.H_REF
OUT = os.path.dirname(os.path.abspath(__file__))
NF = 20   # Floquet 次数の打ち切り


def reflected_field(x, y, ys, h, x0, ntheta=8000, evanescent=True, s_max=1.2):
    """
    無限周期溝の反射場。x, y は 1 次元配列（y は Γ からの高さ）、戻り値は (len(y), len(x))。
    x0: 溝の左端の位置（x = i T + x0）。evanescent=False なら伝搬する反射次数のみ。
    """
    xi, w = np.polynomial.legendre.leggauss(ntheta)
    # 伝搬する入射成分: k_G = k sin(theta), dk_G / k_p = d theta
    th = 0.5 * np.pi * xi * (1 - 1e-12)
    kg_list = list(K * np.sin(th))
    wt_list = list(0.5 * np.pi * w + 0j)
    # エバネッセントな入射成分: k_G = +-k cosh(s), k_p = i k sinh(s), dk_G / k_p = -i ds
    # （|k_G| が k に近い成分は高さ方向の減衰が遅く、音源が遠くても無視できない）
    ne = ntheta // 4
    xe, we = np.polynomial.legendre.leggauss(ne)
    s = 0.5 * s_max * (xe + 1) + 1e-9
    for sg in ((+1.0, -1.0) if s_max > 0 else ()):   # s_max <= 0 でエバネッセント入射を省く
        kg_list += list(sg * K * np.cosh(s))
        wt_list += list(-1j * 0.5 * s_max * we)
    out = np.zeros((len(y), len(x)), dtype=complex)
    for kg0, wq in zip(kg_list, wt_list):
        R, kgn, kpn = gm.groove_mm(kg0, K, T, W, h, NF, gm.M_GRV)
        kp0 = kpn[NF]
        R = R * np.exp(-1j * (kgn - kg0) * x0)
        sel = np.ones(len(R), bool) if evanescent else (np.abs(kpn.imag) < 1e-12)
        if not np.any(sel):
            continue
        amp = (1j / (4 * np.pi)) * wq * np.exp(1j * kp0 * ys) * R[sel]
        out += (np.exp(1j * np.outer(y, kpn[sel])) * amp[None, :]) @ np.exp(1j * np.outer(kgn[sel], x))
    return out


def main():
    d = np.load(os.path.join(OUT, "case3_step2_fields.npz"))
    ox, oy = d["obs_x"], d["obs_y"]
    XX, YY = np.meshgrid(ox, oy)
    pts = np.c_[XX.ravel(), YY.ravel()]
    yh = oy - gc.Y_TOP
    ys = gc.SRC[1] - gc.Y_TOP
    p_dir = (0.25j * hankel1(0, K * np.hypot(XX - gc.SRC[0], YY - gc.SRC[1])))
    # 溝の左端: x = -L/2 + i T + X0。L/T が整数なので x mod T = X0 と同じ
    x0 = (-gc.L / 2 + gc.X0) % T

    # --- 合成の確認: h -> 0 で鏡像法に一致するか / check against the image source ---
    p_img = p_dir + 0.25j * hankel1(0, K * np.hypot(XX - gc.SRC[0], YY - (2 * gc.Y_TOP - gc.SRC[1])))
    p_chk = p_dir + reflected_field(ox, yh, ys, 1e-9, x0, 4000)
    chk = gc.rel(p_chk, p_img)

    ref_all = p_dir + reflected_field(ox, yh, ys, H, x0, 8000, True)     # エバネッセント次数を含む
    ref_prop = p_dir + reflected_field(ox, yh, ys, H, x0, 8000, False)   # 伝搬次数のみ
    ref_half = p_dir + reflected_field(ox, yh, ys, H, x0, 4000, True)
    quad = gc.rel(ref_half, ref_all)

    pA, pD = d["pA"], d["pD"]
    # 提案法（M = 400、要素 0.033 m と 0.01 m）
    pB = {}
    for hmax in [4.0 / 120, 0.01]:
        mB = gc.Mesh(gc.slab_vertices(False), hmax)
        Cr, grid = gc.build_Cr_shifted(400)
        Bt = gc.build_Bt(Cr, grid, mB.mid[mB.top, 0])
        p, Bf = gc.solve(mB, Bt)
        pB[hmax] = gc.field(mB, p, Bf, pts).reshape(XX.shape)
    pBm = pB[0.01]

    hgt = (YY - gc.Y_TOP) / LAM
    bands = {"all": hgt > 0, "h<0.3lam": hgt < 0.3, "0.3-1lam": (hgt >= 0.3) & (hgt < 1),
             "h>1lam": hgt >= 1, "h>1lam,|x|<1m": (hgt >= 1) & (np.abs(XX) < 1)}
    pairs = [("D flat rigid slab (BEM) vs image source [solver floor]", pD, p_img),
             ("B proposed vs infinite reference (propagating orders only)", pBm, ref_prop),
             ("B proposed vs infinite reference (with evanescent orders)", pBm, ref_all),
             ("A geometry-resolved vs infinite reference (with evanescent orders)", pA, ref_all),
             ("A geometry-resolved vs infinite reference (propagating orders only)", pA, ref_prop),
             ("B proposed vs A geometry-resolved", pBm, pA),
             ("B proposed (h=0.033) vs infinite reference (propagating orders only)", pB[4.0 / 120], ref_prop)]
    rows = ["comparison," + ",".join(bands.keys())]
    for name, a, b in pairs:
        rows.append(name + "," + ",".join(f"{gc.rel(a, b, m)*100:.2f}" for m in bands.values()))
    rows += ["", f"check: synthesis (h->0) vs image source [%],{chk*100:.3f}",
             f"check: quadrature 4000 vs 8000 points [%],{quad*100:.3f}"]
    open(os.path.join(OUT, "case3_step3_errors.csv"), "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))
    np.savez_compressed(os.path.join(OUT, "case3_step3_fields.npz"), obs_x=ox, obs_y=oy,
                        ref_all=ref_all, ref_prop=ref_prop, p_img=p_img, pB_M400=pBm)

    # ---- 図 ----
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
    ext = [ox[0], ox[-1], oy[0], oy[-1]]
    vmax = np.percentile(np.abs(pA), 99.5)
    dm = 0.3 * vmax
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.8))
    panels = [("(a) Infinite periodic reference  |p|", np.abs(ref_all), "Reds", vmax),
              ("(b) B: proposed  |p|", np.abs(pBm), "Reds", vmax),
              ("(c) A: geometry-resolved, 20 grooves  |p|", np.abs(pA), "Reds", vmax),
              ("(d) |D - image source|: solver floor", np.abs(pD - p_img), "Blues", dm),
              ("(e) |B - infinite ref (propagating)|", np.abs(pBm - ref_prop), "Blues", dm),
              ("(f) |A - infinite ref|: finite array", np.abs(pA - ref_all), "Blues", dm),
              ("(g) |B - A|", np.abs(pBm - pA), "Blues", dm)]
    for a, (ttl, dat, cm, vm) in zip(ax.ravel(), panels):
        im = a.imshow(dat, origin="lower", extent=ext, cmap=cm, vmin=0, vmax=vm, aspect="equal")
        plt.colorbar(im, ax=a, fraction=0.04)
        a.set_title(ttl); a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    a = ax[1, 3]
    hs = hgt[:, 0]
    for name, p, q, ls in [("D vs image source (floor)", pD, p_img, ":"),
                           ("B vs infinite ref (propagating)", pBm, ref_prop, "-"),
                           ("A vs infinite ref (with evanescent)", pA, ref_all, "--"),
                           ("B vs A", pBm, pA, "-.")]:
        a.semilogy(hs, [np.linalg.norm(p[i] - q[i]) / np.linalg.norm(q[i]) * 100 for i in range(len(hs))], ls, label=name)
    a.set_xlabel("height above $\\Gamma$ / $\\lambda$"); a.set_ylabel("relative $L^2$ error per row [%]")
    a.set_title("(h) Error versus height"); a.legend(fontsize=7); a.grid(alpha=0.3, which="both")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "case3_step3_separation.png"))


if __name__ == "__main__":
    main()
