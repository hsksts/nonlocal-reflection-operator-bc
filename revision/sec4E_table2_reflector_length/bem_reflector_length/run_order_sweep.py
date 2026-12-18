# -*- coding: utf-8 -*-
"""
run_order_sweep.py
==================
Case 2（周期スリット、1500 Hz）で、モード整合法のフロケ次数の打ち切り N を細かく変えたときの影響を調べる。
  (1) 参照解（エバネッセント成分あり）の N = 1..8, 10, 12 を、N = 16 と比べる。伝搬成分のみの参照解（N = 1, 2, 3, 8）も比べる。
  (2) 作用素の N を 1..8 に変える（伝搬成分のみ / 台 3k）。参照解は N = 16。局所反応モデル（既往法）も計算する。
  (3) 作用素を固定し（伝搬成分のみ N = 2、台 3k N = 8、局所反応モデル）、参照解の N を変える。
境界要素法は L = 4 m（要素数 120）と 16 m（要素数 480）。誤差は全音圧の相対 L2 誤差。
出力: order_sweep.csv   図は make_order_sweep_figure.py
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common")); sys.path.insert(0, HERE)
import paper_setup as ps
import groove_bem_compare as gc
import case2_ext as cx
from reference_B import ref_cont
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
pb = ps.Problem(); K = pb.k
hgt = (pts[:, 1] - ps.Y_BC) / pb.lam
REF_ORD = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16]
refs = {n: ref_cont(pb, ox, oy, True, True, nord=n) for n in REF_ORD}
refs_prop = {n: ref_cont(pb, ox, oy, False, False, nord=n) for n in (1, 2, 3, 8)}   # 入射・反射とも伝搬成分のみ
conv = refs[16]
def local_bem(q, Nb):
    """局所反応モデル: 開口（x mod T < aT）で Z0*beta = 1、剛な部分で 0"""
    ps._set_k(q); m = ps.OpenSegment(q.L, Nb); xs = m.mid[:, 0]
    Gm, Hm = gc.influence(m, m.mid, self_term=True)
    Bt = np.diag(np.where(np.mod(xs, ps.T_SLIT) < ps.A_SLIT * ps.T_SLIT, 1.0, 0.0)).astype(complex)
    p = np.linalg.solve(0.5 * np.eye(Nb) + Hm - 1j * q.k * Gm @ Bt, gc.p_inc(m.mid))
    return gc.field(m, p, Bt, pts)
sols = {}
for L, Nb in [(4.0, 120), (16.0, 480)]:
    q = ps.Problem(L=L); M = int(round(200 * L / 4))
    sols[(L, "local", 0)] = local_bem(q, Nb)
    for nc in range(1, 9):
        ps.N_ORD = nc; Cr, g = ps.cr_case2(q, M); sols[(L, "prop", nc)] = ps.solve_segment(q, Nb, Cr, g, pts)
        cx.NORD = nc; sols[(L, "3k", nc)] = cx.bem("slit", q, Nb, pts, 3.0, 2 * K / M)
rel = ps.rel
REG = (("whole", None), ("within 0.3 lambda", hgt < 0.3), ("beyond 1 lambda", hgt >= 1))
rows = ["table,L_m,model,operator_order,reference,reference_order,region,error_percent"]
for n in REF_ORD[:-1]:
    for reg, msk in REG:
        rows.append(f"reference convergence,,,,with evanescent,{n},{reg},{rel(refs[n], conv, msk):.3f}")
for n, r in refs_prop.items():
    for reg, msk in REG:
        rows.append(f"reference convergence,,,,propagating only,{n},{reg},{rel(r, conv, msk):.3f}")
for (L, mdl, nc), f in sols.items():
    rows.append(f"operator order,{L:.0f},{mdl},{nc},with evanescent,16,whole,{rel(f, conv):.3f}")
for L in (4.0, 16.0):
    for mdl, nc in (("local", 0), ("prop", 2), ("3k", 8)):
        for n in REF_ORD:
            rows.append(f"reference order,{L:.0f},{mdl},{nc},with evanescent,{n},whole,{rel(sols[(L, mdl, nc)], refs[n]):.3f}")
        for n, r in refs_prop.items():
            rows.append(f"reference order,{L:.0f},{mdl},{nc},propagating only,{n},whole,{rel(sols[(L, mdl, nc)], r):.3f}")
open(os.path.join(HERE, "order_sweep.csv"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
