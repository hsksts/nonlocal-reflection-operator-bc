# -*- coding: utf-8 -*-
"""
run_reference_truncation.py
===========================
Case 2 の参照解で、フロケ次数の打ち切りを変えたら結果がどう変わるかを調べる（1500 Hz）。
  参照解: エバネッセント成分あり・次数 1 / 2 / 3 / 8、および「入射・反射とも伝搬成分のみ」（次数 1 / 8）
  境界要素法: 伝搬成分のみの作用素（C_r の次数 1 / 2）、台 3k の作用素（次数 8）。L = 4 m（要素数 120）と 16 m（要素数 480）
出力: reference_truncation.csv（参照解ごとの相対 L2 誤差）
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common")); sys.path.insert(0, HERE)
import paper_setup as ps
import case2_ext as cx
from reference_B import ref_cont
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
pb = ps.Problem(); K = pb.k
hgt = (pts[:, 1] - ps.Y_BC) / pb.lam
refs = {n: ref_cont(pb, ox, oy, True, True, nord=n) for n in (1, 2, 3, 8)}
refs["prop_n1"] = ref_cont(pb, ox, oy, False, False, nord=1)   # 入射・反射とも伝搬成分のみ、次数 ±1 まで
refs["prop_n8"] = ref_cont(pb, ox, oy, False, False, nord=8)
print("参照解どうしの差（次数 8・エバネッセント成分ありを基準）: 全体 / 境界から 0.3 波長以内 / 1 波長以上")
for k_, r in refs.items():
    if k_ != 8:
        print(k_, "%.2f%%  %.2f%%  %.2f%%" % (ps.rel(r, refs[8]), ps.rel(r, refs[8], hgt < 0.3), ps.rel(r, refs[8], hgt >= 1)))
rows = ["L_m,operator,reference,error_percent"]
for L, Nb in [(4.0, 120), (16.0, 480)]:
    q = ps.Problem(L=L); M = int(round(200 * L / 4)); sols = {}
    for nc in (1, 2):
        ps.N_ORD = nc; Cr, g = ps.cr_case2(q, M); sols[f"propagating only (Cr order {nc})"] = ps.solve_segment(q, Nb, Cr, g, pts)
    cx.NORD = 8; sols["support 3k (order 8)"] = cx.bem("slit", q, Nb, pts, 3.0, 2 * K / M)
    for sn, f in sols.items():
        for k_, r in refs.items():
            rows.append(f"{L:.0f},{sn},{k_},{ps.rel(f, r):.2f}"); print(rows[-1], flush=True)
open(os.path.join(HERE, "reference_truncation.csv"), "w").write("\n".join(rows) + "\n")
