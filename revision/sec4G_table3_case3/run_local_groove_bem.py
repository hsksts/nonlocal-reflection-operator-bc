# -*- coding: utf-8 -*-
"""
run_local_groove_bem.py
=======================
Case 3（周期的な矩形の溝、1500 Hz、反射体 4 m）に、局所反応モデルを当てはめた場合の誤差を境界要素法で求める（2026-12-08）。

局所反応モデル / locally reacting model
  平らな上面のうち、溝の開口部（各周期の中央、幅 W = 0.10 m）に、深さ H = 0.02 m の閉じた管の規格化アドミタンス
      beta_g = -i tan(k H)        （時間規約 exp(-i omega t)、境界条件 dp/dy + i k beta p = 0）
  を与え、溝のない部分（ランド）は剛（beta = 0）とする。対角のアドミタンス（点ごとに決まる）で、溝どうしの結合や
  開口端の補正は含まない。溝の中を平面波だけが伝わるとした古典的なモデル（幅 0.10 m は半波長 0.114 m より狭い）。

比較 / comparison
  参照解: 溝を 2.5 mm の要素でメッシュ化した境界要素法の解（3600 要素。表 III の Case 3 と同じ case3_step2_fields.npz の pA）
  平らなモデル: 要素寸法 10 mm（820 要素）。表 III・図 9 の提案法と同じメッシュ

出力 / outputs: local_groove_bem.csv、local_groove_bem_fields.npz（作図用の 161 x 136 点の音場）
実行 / run: python run_local_groove_bem.py   （Claude の環境で約 3 分）
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REV = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(REV, "common"))
import groove_bem_compare as gc

d = np.load(os.path.join(REV, "sec4G_table3_case3", "case3_step2_fields.npz"))
XX, YY = np.meshgrid(d["obs_x"], d["obs_y"]); pts = np.c_[XX.ravel(), YY.ravel()]; pA = d["pA"].ravel()
fx, fy = np.linspace(-2, 2, 161), np.linspace(-1.45, 1.95, 136)
FX, FY = np.meshgrid(fx, fy); fpts = np.c_[FX.ravel(), FY.ravel()]

mB = gc.Mesh(gc.slab_vertices(False), 0.01); xs = mB.mid[mB.top, 0]
# 溝の開口部の判定: 溝の左端は x = -L/2 + i T + X0、幅 W
xr = np.mod(xs + gc.L / 2 - gc.X0, gc.T); is_open = xr < gc.W
print("flat-model elements:", mB.n, " top elements:", len(xs), " open:", int(is_open.sum()), flush=True)
kH = gc.K * gc.H
rows = ["model,beta_open_real,beta_open_imag,error_percent"]; out = {}
for name, beta in [("local_tube", -1j * np.tan(kH)), ("local_tube_opposite_sign_check", +1j * np.tan(kH))]:
    Bt = np.diag(np.where(is_open, beta, 0.0).astype(complex))
    p, Bf = gc.solve(mB, Bt)
    e = gc.rel(gc.field(mB, p, Bf, pts), pA) * 100
    rows.append("%s,%.4f,%.4f,%.2f" % (name, beta.real, beta.imag, e)); print(rows[-1], flush=True)
    if name == "local_tube":
        out["p_local"] = gc.field(mB, p, Bf, fpts); out["err"] = e
open(os.path.join(HERE, "local_groove_bem.csv"), "w").write("\n".join(rows) + "\n")
np.savez_compressed(os.path.join(HERE, "local_groove_bem_fields.npz"), fx=fx, fy=fy, p_local=out["p_local"], err=out["err"], kH=kH)
