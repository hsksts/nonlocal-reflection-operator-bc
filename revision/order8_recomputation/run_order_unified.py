# -*- coding: utf-8 -*-
"""
run_order_unified.py
====================
Case 2（周期スリット）のモードマッチングの打ち切り次数を 1 つの値にそろえた場合に、
原稿の数値がどう変わるかを調べる（境界要素法の分）。
  いまの原稿: 主ベンチマーク（図 5・6、要素数、M のしきい値の一部）は |n| <= 2、
              表 II と M のしきい値は |n| <= 6、拡張した台と参照解は |n| <= 8。
  ここでは、作用素 C_r を作る次数を ORDER（既定 8）にそろえて同じ項目を計算する。
  参照解（無限周期面、reference_B.ref_cont）は、もともと |n| <= 8。

実行: python run_order_unified.py [ORDER]
出力: order_unified_bem_order<ORDER>.csv、bem_case2_M200_pobs_order<ORDER>.npy（図 5 用の音場）
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("common", os.path.join("sec4E_table2_reflector_length", "bem_reflector_length")):          # 改訂用フォルダの中の共通スクリプトを使う
    sys.path.insert(0, os.path.join(HERE, "..", d))
import paper_setup as ps
import case2_ext as cx
from reference_B import ref_cont

ORDER = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ps.N_ORD = ORDER; cx.NORD = ORDER
OUT = os.path.join(HERE, f"order_unified_bem_order{ORDER}.csv")
ox = np.linspace(-2, 2, 81); oy88 = np.linspace(-1.45, 1.95, 88); oy175 = np.linspace(-1.45, 1.95, 175)
def grid(oy):
    X, Y = np.meshgrid(ox, oy); return np.c_[X.ravel(), Y.ravel()]
pts88, pts175 = grid(oy88), grid(oy175)
rows = ["item,condition,error_percent"]
def add(item, cond, e):
    rows.append(f"{item},{cond},{e:.3f}"); print(rows[-1], flush=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(rows) + "\n")

t0 = time.time()
pb = ps.Problem()
B175 = ref_cont(pb, ox, oy175, True, True, nord=ORDER)
B88 = ref_cont(pb, ox, oy88, True, True, nord=ORDER)
np.save(os.path.join(HERE, f"ref_case2_infinite_B_order{ORDER}.npy"), B175.reshape(175, 81))

# (1) 図 6: 境界要素法の M の掃引（L = 4 m、Nb = 120、観測点 81 x 175）
for M in [5, 20, 35, 50, 100, 150, 200]:
    Cr, g = ps.cr_case2(pb, M); f = ps.solve_segment(pb, 120, Cr, g, pts175)
    add("BEM M sweep (Fig. 6)", f"M={M}", ps.rel(f, B175))
    if M == 200:
        np.save(os.path.join(HERE, f"bem_case2_M200_pobs_order{ORDER}.npy"), f.reshape(175, 81))

# (2) 境界要素法の要素数（L = 4 m、M = 200）
Cr, g = ps.cr_case2(pb, 200)
for Nb in (120, 240, 480, 960):
    f = ps.solve_segment(pb, Nb, Cr, g, pts88); add("BEM element count", f"Nb={Nb}", ps.rel(f, B88))

# (3) M のしきい値（Sec. IV D）
for f0, L in [(1500.0, 4.0), (1500.0, 2.0), (1500.0, 8.0), (750.0, 4.0), (3000.0, 4.0)]:
    q = ps.Problem(freq=f0, L=L); Nb = int(round(120 * (f0 / 1500) * (L / 4)))
    b = ref_cont(q, ox, oy88, True, True, nord=ORDER)
    for ratio in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        M = int(round(ratio * 2 * L / q.lam)); Cr, g = ps.cr_case2(q, M)
        f = ps.solve_segment(q, Nb, Cr, g, pts88)
        add("M threshold", f"{f0:.0f} Hz L={L:.0f} m M/(2L/lambda)={ratio} M={M}", ps.rel(f, b))

# (4) 表 II の条件（周波数と反射面長）と、L = 16 m で台を広げた場合
for f0, L in [(1500.0, 4.0), (1500.0, 8.0), (1500.0, 16.0), (500.0, 4.0), (1000.0, 4.0), (2000.0, 4.0), (3000.0, 4.0),
              (500.0, 16.0), (1000.0, 16.0), (2000.0, 16.0), (3000.0, 16.0), (1000.0, 8.0)]:
    q = ps.Problem(freq=f0, L=L)
    Nb = int(round(120 * (f0 / 1500) * (L / 4))); M = int(round(200 * (f0 / 1500) * (L / 4)))
    rB = ref_cont(q, ox, oy88, True, True, nord=ORDER)
    Cr, g = ps.cr_case2(q, M); f = ps.solve_segment(q, Nb, Cr, g, pts88)
    add("BEM Table II setting (propagating only)", f"{f0:.0f} Hz L={L:.0f} m Nb={Nb} M={M}", ps.rel(f, rB))
    if L >= 16 or f0 == 1500.0:
        dk = 2 * q.k / M
        for r in ([1.0, 1.2, 1.5, 2.0, 3.0] if (L >= 16 and f0 == 1500.0) else [1.0, 3.0]):
            fe = cx.bem("slit", q, Nb, pts88, r, dk)
            add(f"BEM half-shifted grid k_max={r:g}k", f"{f0:.0f} Hz L={L:.0f} m Nb={Nb}", ps.rel(fe, rB))
print("done %.0f s" % (time.time() - t0), flush=True)
