# -*- coding: utf-8 -*-
"""
run_refB_all.py
===============
Case 2 の「無限の参照」が原稿の中で 2 種類あることの影響を調べる。
  参照 A: 図 5・6、表 II、要旨の値に使っている参照（ref_case2_infinite.npy）。
          減衰する入射成分は剛壁反射とし、反射波は伝搬する次数だけを合成。
  参照 B: 表 III に使っている参照。開口のアドミタンスを k_perp/k に解析接続し、入射・反射とも減衰成分を含める。
          （原稿 Sec. IV B の文章「including evanescent components ... mode-matching response」と Sec. IV F の定義に合うのは B）
(1) 参照 B の収束確認  (2) 保存済みの音場（公開データ、有限要素法の M 掃引）の誤差  (3) 境界要素法の M 掃引
(4) 表 II の条件（周波数、長さ）  (5) L = 16 m で台を 3k に広げた場合（各周波数）
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
import paper_setup as ps
import case2_ext as cx
from reference_B import ref_cont
ps.N_ORD = 6; cx.NORD = 8
ox = np.linspace(-2, 2, 81); oy88 = np.linspace(-1.45, 1.95, 88); oy175 = np.linspace(-1.45, 1.95, 175)
def grid(oy):
    X, Y = np.meshgrid(ox, oy); return np.c_[X.ravel(), Y.ravel()]
pts88, pts175 = grid(oy88), grid(oy175)
rows = ["item,condition,vs_reference_A_percent,vs_reference_B_percent"]
def add(item, cond, a, b):
    rows.append(f"{item},{cond},{a:.2f},{b:.2f}"); print(rows[-1], flush=True)
    open("refB_all.csv", "w").write("\n".join(rows) + "\n")
pb = ps.Problem(); K = pb.k
# (1) 収束
b0 = ref_cont(pb, ox, oy88, True, True)
for name, kw in [("s_max 2.0", dict(s_max=2.0)), ("orders 12", dict(nord=12)), ("ntheta 9000", dict(ntheta=9000))]:
    print("convergence of reference B:", name, "change %.4f%%" % ps.rel(ref_cont(pb, ox, oy88, True, True, **kw), b0), flush=True)
# (2) 保存済みの音場
A175 = np.load(os.path.join(ROOT, "28_infinite_reference_only", "ref_case2_infinite.npy")).ravel()
B175 = ref_cont(pb, ox, oy175, True, True); np.save("ref_case2_infinite_B.npy", B175.reshape(175, 81))
print("A vs B on 175 grid: %.2f%%" % ps.rel(A175, B175), flush=True)
for n in ["bem_case2_M200", "fem_case2_M200", "bem_loc_case2", "fem_loc_case2"]:
    f = np.load(os.path.join(ROOT, "..", "nonlocal-reflection-operator-bc", "data", "fields", f"{n}_pobs.npy")).ravel()
    add("published field", n, ps.rel(f, A175), ps.rel(f, B175))
for M in [5, 20, 35, 50, 100, 150, 200]:
    f = np.load(os.path.join(ROOT, "38_fig6_infinite", f"fem_case2_M{M:03d}_pobs_recomputed.npy")).ravel()
    add("FEM M sweep (recomputed fields)", f"M={M}", ps.rel(f, A175), ps.rel(f, B175))
# (3) 境界要素法の M 掃引
ps.N_ORD = 2
for M in [5, 20, 35, 50, 100, 150, 200]:
    Cr, g = ps.cr_case2(pb, M); f = ps.solve_segment(pb, 120, Cr, g, pts175)
    add("BEM M sweep", f"M={M}", ps.rel(f, A175), ps.rel(f, B175))
ps.N_ORD = 6
# (4)(5) 表 II の条件と、台を広げた場合
for f0, L in [(1500.0, 4.0), (1500.0, 8.0), (1500.0, 16.0), (500.0, 4.0), (1000.0, 4.0), (2000.0, 4.0), (3000.0, 4.0),
              (500.0, 16.0), (1000.0, 16.0), (2000.0, 16.0), (3000.0, 16.0), (1000.0, 8.0)]:
    q = ps.Problem(freq=f0, L=L)
    Nb = int(round(120 * (f0 / 1500) * (L / 4))); M = int(round(200 * (f0 / 1500) * (L / 4)))
    rA = ps.ref_slit(q, ox, oy88).ravel(); rB = ref_cont(q, ox, oy88, True, True)
    Cr, g = ps.cr_case2(q, M); f = ps.solve_segment(q, Nb, Cr, g, pts88)
    add("BEM Table II setting (propagating only)", f"{f0:.0f} Hz L={L:.0f} m Nb={Nb} M={M}", ps.rel(f, rA), ps.rel(f, rB))
    if L >= 16 or (f0 == 1500.0):
        dk = 2 * q.k / M
        for r in [1.0, 3.0]:
            fe = cx.bem("slit", q, Nb, pts88, r, dk)
            add(f"BEM half-shifted grid k_max={r:.0f}k", f"{f0:.0f} Hz L={L:.0f} m Nb={Nb}", ps.rel(fe, rA), ps.rel(fe, rB))
    f1 = ps.solve_segment(q, Nb, None, None, pts88)
    add("BEM Case 1 vs image source", f"{f0:.0f} Hz L={L:.0f} m Nb={Nb}", ps.rel(f1, ps.ref_rigid(q, pts88)), ps.rel(f1, ps.ref_rigid(q, pts88)))
print("done", flush=True)
