# -*- coding: utf-8 -*-
"""
run_table_values.py
===================
改訂稿の表に載せる数値を、原稿と同じ実装（[-k, k] の一様格子、最近傍 bin、伝搬成分のみ）で揃えて計算する。
  (1) 周波数の掃引: 1 波長あたりの要素数と M / (2L/lambda) を 1500 Hz の原稿の条件（N_b = 120、M = 200）と同じ比に保つ
  (2) 反射体長さの掃引: 窓つきの参照（窓の幅 = L）と無限の参照
参照解: Case 1 は鏡像法（無限）と窓つき、Case 2 は窓つき（原稿の方式、伝搬成分のみ）。
モードマッチングの打ち切り次数は引数で指定する（既定 8）。元の sec4E_table2_reflector_length/windowed_reference は次数 6。
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import paper_setup as ps
import case2_ext as cx
ORDER = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ps.N_ORD = ORDER; cx.NORD = ORDER
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
rows = ["study,freq_Hz,L_m,Nb,M,case1_vs_infinite,case1_vs_windowed,case2_vs_windowed"]
def run(f, L):
    pb = ps.Problem(freq=f, L=L)
    Nb = int(round(120 * (f / 1500) * (L / 4))); M = int(round(200 * (f / 1500) * (L / 4)))
    Cr, grid = ps.cr_case2(pb, M)
    f1 = ps.solve_segment(pb, Nb, None, None, pts); f2 = ps.solve_segment(pb, Nb, Cr, grid, pts)
    w1 = cx.windowed_reference("rigid", pb, ox, oy, 0.9999, False); w2 = cx.windowed_reference("slit", pb, ox, oy, 0.9999, False)
    return Nb, M, ps.rel(f1, ps.ref_rigid(pb, pts)), ps.rel(f1, w1), ps.rel(f2, w2)
for f in [500.0, 1000.0, 1500.0, 2000.0, 3000.0]:
    r = run(f, 4.0); rows.append(f"frequency,{f:.0f},4.0,{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f}"); print(rows[-1], flush=True)
for L in [2.0, 4.0, 8.0, 16.0]:
    r = run(1500.0, L); rows.append(f"length,1500,{L},{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f}"); print(rows[-1], flush=True)
open(os.path.join(HERE, f"table_values_order{ORDER}.csv"), "w").write("\n".join(rows) + "\n")
