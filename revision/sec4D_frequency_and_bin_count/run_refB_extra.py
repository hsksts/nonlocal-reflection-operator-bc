# -*- coding: utf-8 -*-
"""
run_refB_extra.py
=================
参照 B（無限周期面の厳密な合成。開口のアドミタンスを k_perp/k に解析接続、入射・反射とも減衰成分を含む）に対して、
原稿に載せている残りの数値を計算し直す。
  (a) 境界要素法の要素数の収束（L = 4 m、M = 200）
  (b) 有限要素法（構造格子による再実装）の要素寸法の収束。保存済みの音場（19_fem_consistent）を使う
  (c) M のしきい値（2L/lambda）の確認：長さ 2、4、8 m、周波数 750、1500、3000 Hz
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sec4E_table2_reflector_length", "bem_reflector_length"))   # reference_B
import paper_setup as ps
from reference_B import ref_cont
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
rows = ["item,condition,vs_reference_A_percent,vs_reference_B_percent"]
def add(item, cond, a, b):
    rows.append(f"{item},{cond},{a:.2f},{b:.2f}"); print(rows[-1], flush=True)
    open("refB_extra.csv", "w").write("\n".join(rows) + "\n")
pb = ps.Problem(); ps.N_ORD = 6
rA = ps.ref_slit(pb, ox, oy).ravel(); rB = ref_cont(pb, ox, oy, True, True)
# (b)
mask = np.hypot(pts[:, 0], pts[:, 1]) > 0.05
for h in (0.01, 0.00625, 0.005):
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"fem_fields_h{h:g}.npz"))
    add("FEM element size (structured grid) Case 2 propagating only", f"h={h*1000:g} mm", ps.rel(d["case2_prop"], rA, mask), ps.rel(d["case2_prop"], rB, mask))
    for kname in d.files:
        if kname not in ("case1", "case2_prop") and d[kname].size == rA.size:
            add(f"FEM element size, field '{kname}'", f"h={h*1000:g} mm", ps.rel(d[kname], rA, mask), ps.rel(d[kname], rB, mask))
# (a)
ps.N_ORD = 2
Cr, g = ps.cr_case2(pb, 200)
for Nb in (120, 240, 480, 960):
    f = ps.solve_segment(pb, Nb, Cr, g, pts); add("BEM element count, L=4 m, M=200", f"Nb={Nb}", ps.rel(f, rA), ps.rel(f, rB))
# (c)
ps.N_ORD = 6
for f0, L in [(1500.0, 4.0), (1500.0, 2.0), (1500.0, 8.0), (750.0, 4.0), (3000.0, 4.0)]:
    q = ps.Problem(freq=f0, L=L); Nb = int(round(120 * (f0 / 1500) * (L / 4)))
    a = ps.ref_slit(q, ox, oy).ravel(); b = ref_cont(q, ox, oy, True, True)
    for ratio in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        M = int(round(ratio * 2 * L / q.lam)); Cr, g = ps.cr_case2(q, M)
        f = ps.solve_segment(q, Nb, Cr, g, pts)
        add("M threshold", f"{f0:.0f} Hz L={L:.0f} m M/(2L/lambda)={ratio} M={M}", ps.rel(f, a), ps.rel(f, b))
print("done")
