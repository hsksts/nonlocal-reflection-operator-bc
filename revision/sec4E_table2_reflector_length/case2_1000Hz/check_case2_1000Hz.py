# -*- coding: utf-8 -*-
"""
check_case2_1000Hz.py
=====================
Case 2（周期スリット、T = 0.2 m）で、1000 Hz・L = 4 m の誤差（無限の参照に対して 14.7%）だけが大きい理由を調べる。
プログラムの誤りではないことの確認と、物理的な説明の裏づけを兼ねる。

調べること / checks
  (1) 無限の参照解を、別の計算法（窓の幅を十分に広げた角スペクトル合成）で作り直し、一致するか
  (2) モード整合法の反射係数が、エネルギーの上限（反射パワー <= 入射パワー）を守っているか（1000 Hz）
  (3) 周波数を細かく振って（600〜2000 Hz）、L = 4 m と 16 m の誤差がどこで大きくなるか
      予想: 1 次の回折波が伝搬し始める入射角 theta_c = asin(lambda/T - 1) が、
            反射面の端を見込む角 theta_e = atan((L/2)/h_s) に近い周波数で最大になる
            （L = 4 m: 約 950 Hz、L = 16 m: 約 865 Hz。857.5 Hz 未満では回折波は伝搬しない）
  (4) 1000 Hz で、無限の参照解のうち「反射面の外（|x| > L/2）に入射した成分から来る音場」を、
      鏡面反射（0 次）と回折波（0 次以外）に分けて大きさを比べる

実行: python check_case2_1000Hz.py
出力: case2_frequency_sweep.csv、case2_1000Hz_decomposition.csv、case2_1000Hz_check.png
"""
import os, sys, time
import numpy as np
from scipy.special import hankel1
HERE = os.path.dirname(os.path.abspath(__file__))
for d in (os.path.join("..", "common"), "bem_reflector_length"):
    sys.path.insert(0, os.path.join(HERE, "..", d))
import paper_setup as ps
import case2_ext as cx
from mode_matching_utils import mode_matching, ky_complex

ORDER = 8
ps.N_ORD = ORDER; cx.NORD = ORDER
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
T = ps.T_SLIT; C0 = 343.0


def ref_orders(pb, which="all", ntheta=6000, s_max=1.2):
    """無限周期面の反射場（入射場は含めない）。which: 'all' / 'specular'（0 次のみ）/ 'diffracted'（0 次以外）"""
    k = pb.k; yh, ys = oy - ps.Y_BC, pb.src[1] - ps.Y_BC
    xi, w = np.polynomial.legendre.leggauss(ntheta)
    kgs = list(k * np.sin(0.5 * np.pi * xi * (1 - 1e-12))); wts = list(0.5 * np.pi * w + 0j)
    xe, we = np.polynomial.legendre.leggauss(ntheta // 4)
    s = 0.5 * s_max * (xe + 1) + 1e-9
    for sg in (1.0, -1.0):
        kgs += list(sg * k * np.cosh(s)); wts += list(-1j * 0.5 * s_max * we)
    out = np.zeros((len(oy), len(ox)), complex)
    for kg0, wq in zip(kgs, wts):
        g2 = complex(ky_complex(kg0, k)) / k
        R, kxn = mode_matching(kg0, k, T, ps.A_SLIT, ORDER, ORDER, 0.0, g2)
        kxn = np.real(kxn); kyn = np.array([ky_complex(v, k) for v in kxn])
        spec = np.abs(kxn - kg0) < 1e-9
        sel = np.ones(len(R), bool) if which == "all" else (spec if which == "specular" else ~spec)
        amp = (1j / (4 * np.pi)) * wq * np.exp(1j * complex(ky_complex(kg0, k)) * ys - 1j * kg0 * pb.src[0]) * R[sel]
        out += (np.exp(1j * np.outer(yh, kyn[sel])) * amp[None, :]) @ np.exp(1j * np.outer(kxn[sel], ox))
    return out.ravel()


def windowed_orders(pb, W, which="all", kmax_over_k=3.0, dk=0.05):
    """入射音圧を幅 W の範囲に限って合成した反射場（入射場は含めない）。次数の選び方は ref_orders と同じ"""
    k = pb.k; hs = pb.src[1] - ps.Y_BC; dx = 0.002
    xb = np.arange(-W / 2, W / 2 + dx / 2, dx)
    pbnd = 0.25j * hankel1(0, k * np.hypot(xb - pb.src[0], hs))
    kmax = kmax_over_k * k
    kx = np.arange(-kmax, kmax + dk / 2, dk); kx = kx[np.abs(np.abs(kx) - k) > 1e-6]
    A = np.zeros(len(kx), complex)
    for i0 in range(0, len(xb), 4000):                      # メモリを抑えるため分割して積分
        A += (dx / np.sqrt(2 * np.pi)) * (np.exp(-1j * np.outer(kx, xb[i0:i0 + 4000])) @ pbnd[i0:i0 + 4000])
    yh = oy - ps.Y_BC
    out = np.zeros((len(oy), len(ox)), complex)
    for a, k0 in zip(A, kx):
        R, kxn, kyn = cx.refl("slit", k0, k)
        spec = np.abs(kxn - k0) < 1e-9
        sel = np.ones(len(R), bool) if which == "all" else (spec if which == "specular" else ~spec)
        if np.any(sel):
            out += (dk / np.sqrt(2 * np.pi)) * a * (np.exp(1j * np.outer(yh, kyn[sel])) * R[sel][None, :]) @ np.exp(1j * np.outer(kxn[sel], ox))
    return out.ravel()


def inc(pb):
    return (0.25j * hankel1(0, pb.k * np.hypot(XX - pb.src[0], YY - pb.src[1]))).ravel()


def nrm(a, b):
    return float(np.linalg.norm(a) / np.linalg.norm(b) * 100)


t0 = time.time()
# ---------------- (1) 参照解の独立な確認（1000 Hz） ----------------
pb = ps.Problem(freq=1000.0, L=4.0)
tot_inf = inc(pb) + ref_orders(pb, "all")
print("(1) reference check at 1000 Hz", flush=True)
chk = []
for W in (16.0, 32.0, 64.0):      # 波数の刻み 0.05 rad/m では 2*pi/0.05 = 126 m で像が繰り返すので、窓はそれより十分に狭くする
    r = inc(pb) + windowed_orders(pb, W, "all")
    chk.append((W, ps.rel(r, tot_inf))); print(f"    wide-window synthesis W = {W:g} m vs infinite reference: {chk[-1][1]:.3f} %", flush=True)

# ---------------- (2) 反射係数のエネルギーの確認（1000 Hz） ----------------
k = pb.k; worst = 0.0
for th in np.linspace(-89.5, 89.5, 359):
    kg0 = k * np.sin(np.radians(th))
    R, kxn, kyn = cx.refl("slit", kg0, k)
    prop = np.abs(kyn.imag) < 1e-9
    worst = max(worst, float(np.sum(np.abs(R[prop]) ** 2 * kyn[prop].real) / (k * np.cos(np.radians(th)))))
print(f"(2) max reflected power / incident power over incidence angles at 1000 Hz: {worst:.4f} (must be <= 1)", flush=True)

# ---------------- (4) 1000 Hz、反射面の外から来る成分の内訳 ----------------
rows = ["quantity,percent_of_total_field_norm"]
parts = {}
for which in ("all", "specular", "diffracted"):
    parts[which] = ref_orders(pb, which) - windowed_orders(pb, 4.0, which)     # |x| > 2 m に入射した成分による反射場
    rows.append(f"field from incidence outside the reflector (|x| > 2 m): {which} orders,{nrm(parts[which], tot_inf):.2f}")
    print("(4)", rows[-1], flush=True)
for which in ("specular", "diffracted"):
    rows.append(f"reflected field of the infinite surface: {which} orders,{nrm(ref_orders(pb, which), tot_inf):.2f}"); print("(4)", rows[-1], flush=True)
rows += [f"wide-window synthesis W = {W:g} m vs infinite reference,{e:.3f}" for W, e in chk]
rows.append(f"max reflected/incident power over angles (ratio not percent),{worst:.4f}")
open(os.path.join(HERE, "case2_1000Hz_decomposition.csv"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
np.save(os.path.join(HERE, "outside_field_1000Hz_specular.npy"), parts["specular"].reshape(len(oy), len(ox)))
np.save(os.path.join(HERE, "outside_field_1000Hz_diffracted.npy"), parts["diffracted"].reshape(len(oy), len(ox)))

# ---------------- (3) 周波数の掃引 ----------------
sw = ["freq_Hz,L_m,Nb,M,error_vs_infinite_percent,error_vs_windowed_percent,cut_on_angle_deg,edge_angle_deg"]
freqs = list(range(600, 2001, 50))
for f0 in freqs:
    q4 = ps.Problem(freq=float(f0), L=4.0)
    ref = inc(q4) + ref_orders(q4, "all")
    lam = C0 / f0; s = lam / T - 1
    thc = float(np.degrees(np.arcsin(s))) if 0 <= s <= 1 else float("nan")
    for L in ((4.0, 16.0) if 700 <= f0 <= 1300 else (4.0,)):
        q = ps.Problem(freq=float(f0), L=L)
        Nb = int(round(120 * (f0 / 1500) * (L / 4))); M = int(round(200 * (f0 / 1500) * (L / 4)))
        Cr, g = ps.cr_case2(q, M); f = ps.solve_segment(q, Nb, Cr, g, pts)
        ew = ps.rel(f, cx.windowed_reference("slit", q, ox, oy, 0.9999, False)) if L == 4.0 else float("nan")
        the = float(np.degrees(np.arctan((L / 2) / (q.src[1] - ps.Y_BC))))
        sw.append(f"{f0},{L:g},{Nb},{M},{ps.rel(f, ref):.3f},{ew:.3f},{thc:.2f},{the:.2f}"); print("(3)", sw[-1], f"[{time.time()-t0:.0f} s]", flush=True)
        open(os.path.join(HERE, "case2_frequency_sweep.csv"), "w", encoding="utf-8").write("\n".join(sw) + "\n")
print("done %.0f s" % (time.time() - t0))
