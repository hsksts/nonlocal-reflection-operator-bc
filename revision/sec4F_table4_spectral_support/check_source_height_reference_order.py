# -*- coding: utf-8 -*-
"""
check_source_height_reference_order.py
======================================
音源高さの検討（Sec. IV F）で、参照解のモード整合法の打ち切り次数を、音源が低いときだけ 12 まで上げている。
これを 8 に固定しても結果が変わらないかを調べる。
  設定: 表 III の Case 2 と同じ（L = 16 m、1500 Hz、波数刻み 2k/800）。境界要素数は 480（原稿の値と同じ）。
  比べるもの: 参照解の次数を「8 に固定」した場合と「音源高さに合わせて上げる（これまでの決め方）」場合の
              (1) 参照解どうしの差、(2) 作用素（伝搬成分のみ／台 3k）の誤差
  参照解の積分範囲 s_max は、どちらもこれまでどおり音源高さに合わせて広げる。
実行: python check_source_height_reference_order.py
出力: source_height_reference_order.csv
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("common", os.path.join("sec4E_table2_reflector_length", "bem_reflector_length")):
    sys.path.insert(0, os.path.join(HERE, "..", d))
import paper_setup as ps
import groove_bem_compare as gc
import case2_ext as cx
from reference_B import ref_cont

ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
L, Nb = 16.0, 480
HS = [1.5, 0.75, 0.4, 0.2, 0.1, 0.05]
pb0 = ps.Problem(L=L); K = pb0.k; dk = 2 * K / 800
ps._set_k(pb0)
m = ps.OpenSegment(L, Nb); xs = m.mid[:, 0]
Gm, Hm = gc.influence(m, m.mid, self_term=True)
ops = {}
for name, r in [("propagating only", 1.0), ("support 3k", 3.0)]:
    cx.NORD = 8
    grid, Cr, B = cx.build_B("slit", K, r * (0.999 if r <= 1 else 1.0), dk)
    dx = (xs[-1] - xs[0]) / (len(xs) - 1)
    Bt = (np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)) @ B @ (np.exp(-1j * np.outer(grid, xs)) * dx)
    ops[name] = (Bt, np.linalg.inv(0.5 * np.eye(Nb) + Hm - 1j * K * Gm @ Bt))
rows = ["source_height_m,order_by_rule,reference_difference_order8_vs_rule_percent,model,error_vs_reference_rule_percent,error_vs_reference_order8_percent"]
for hs in HS:
    pb = ps.Problem(L=L, src=(0.0, ps.Y_BC + hs)); ps._set_k(pb)
    smax = max(1.2, float(np.arcsinh(12.0 / hs / K)))
    nord = max(8, int(np.ceil((K * np.cosh(smax) + K) / (2 * np.pi / ps.T_SLIT))) + 3)
    ref_rule = ref_cont(pb, ox, oy, True, True, s_max=smax, nord=nord)
    ref_8 = ref_rule if nord == 8 else ref_cont(pb, ox, oy, True, True, s_max=smax, nord=8)
    d = np.hypot(pts[:, 0] - pb.src[0], pts[:, 1] - pb.src[1]); msk = d > 0.1
    chg = ps.rel(ref_8, ref_rule, msk)
    pin = gc.p_inc(m.mid)
    for name, (Bt, Ainv) in ops.items():
        f = gc.field(m, Ainv @ pin, Bt, pts)
        rows.append(f"{hs},{nord},{chg:.4f},{name},{ps.rel(f, ref_rule, msk):.3f},{ps.rel(f, ref_8, msk):.3f}"); print(rows[-1], flush=True)
    open(os.path.join(HERE, "source_height_reference_order.csv"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
