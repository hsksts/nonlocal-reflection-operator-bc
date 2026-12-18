# -*- coding: utf-8 -*-
# 2 種類の「無限の参照」（Case 2）の差を確認する / compare the two infinite references for Case 2
import os, sys, time
import numpy as np
from scipy.special import hankel1
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import paper_setup as ps
import case2_ext as cx
from mode_matching_utils import mode_matching, ky_complex
pb = ps.Problem(); K = pb.k
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
def ref_cont(pb, ox, oy, evan_inc=True, evan_ref=True, ntheta=6000, s_max=1.2, nord=8):
    k = pb.k; yh, ys = oy - ps.Y_BC, pb.src[1] - ps.Y_BC
    xi, w = np.polynomial.legendre.leggauss(ntheta)
    kgs = list(k * np.sin(0.5 * np.pi * xi * (1 - 1e-12))); wts = list(0.5 * np.pi * w + 0j)
    if evan_inc:
        xe, we = np.polynomial.legendre.leggauss(ntheta // 4)
        s = 0.5 * s_max * (xe + 1) + 1e-9
        for sg in (1.0, -1.0):
            kgs += list(sg * k * np.cosh(s)); wts += list(-1j * 0.5 * s_max * we)
    out = np.zeros((len(oy), len(ox)), complex)
    for kg0, wq in zip(kgs, wts):
        g2 = complex(ky_complex(kg0, k)) / k
        R, kxn = mode_matching(kg0, k, ps.T_SLIT, ps.A_SLIT, nord, nord, 0.0, g2)
        kxn = np.real(kxn); kyn = np.array([ky_complex(v, k) for v in kxn])
        sel = np.ones(len(R), bool) if evan_ref else (np.abs(kyn.imag) < 1e-12)
        amp = (1j / (4 * np.pi)) * wq * np.exp(1j * complex(ky_complex(kg0, k)) * ys - 1j * kg0 * pb.src[0]) * R[sel]
        out += (np.exp(1j * np.outer(yh, kyn[sel])) * amp[None, :]) @ np.exp(1j * np.outer(kxn[sel], ox))
    X, Y = np.meshgrid(ox, oy)
    return (0.25j * hankel1(0, k * np.hypot(X - pb.src[0], Y - pb.src[1])) + out).ravel()
if __name__ == "__main__":
    t = time.time()
    ps.N_ORD = 6
    rA = ps.ref_slit(pb, ox, oy).ravel()            # 原稿の図・表 II の参照（減衰する入射成分は剛壁反射、反射は伝搬次数のみ）
    rB = ref_cont(pb, ox, oy, True, True)           # 表 III の参照（アドミタンスを解析接続、減衰成分も含む）
    rC = ref_cont(pb, ox, oy, True, False)
    rD = ref_cont(pb, ox, oy, False, False)
    hgt = (pts[:, 1] - ps.Y_BC) / pb.lam
    for n, r in [("B full", rB), ("C evan-inc, prop-refl", rC), ("D prop only", rD)]:
        print(n, "vs A: all %.3f%%  h<0.3lam %.3f%%  h>1lam %.3f%%" % (ps.rel(r, rA), ps.rel(r, rA, hgt < 0.3), ps.rel(r, rA, hgt >= 1)))
    print("B vs C %.3f  C vs D %.3f" % (ps.rel(rB, rC), ps.rel(rC, rD)))
    np.save("refA.npy", rA); np.save("refB.npy", rB)
    for L, Nb in [(4.0, 120), (4.0, 240), (16.0, 480), (16.0, 960)]:
        q = ps.Problem(L=L)
        M = int(round(200 * L / 4)); Cr, grid = ps.cr_case2(q, M)
        f2 = ps.solve_segment(q, Nb, Cr, grid, pts)
        f1k = cx.bem("slit", q, Nb, pts, 1.0, 2 * K / (200 * L / 4))
        f3k = cx.bem("slit", q, Nb, pts, 3.0, 2 * K / (200 * L / 4))
        print(f"L={L} Nb={Nb}: paper-Cr vs A {ps.rel(f2, rA):.2f} vs B {ps.rel(f2, rB):.2f} | ext 1k vs A {ps.rel(f1k, rA):.2f} vs B {ps.rel(f1k, rB):.2f} | ext 3k vs A {ps.rel(f3k, rA):.2f} vs B {ps.rel(f3k, rB):.2f}", flush=True)
    print("time", time.time() - t)
