# -*- coding: utf-8 -*-
"""
run_local_groove_fem.py
=======================
Case 3（周期的な矩形の溝、1500 Hz、反射体 4 m）に局所反応モデルを当てはめた場合の誤差を、有限要素法で求める（2026-12-08）。

局所反応モデル: 平らな境界の節点のうち、溝の開口部（幅 0.10 m）にある節点に、深さ H = 0.02 m の閉じた管の規格化アドミタンス
  beta_g = -i tan(k H) を与え、ほかは剛とする（run_local_groove_bem.py と同じモデル。Case 2 の局所反応モデルと同じ組み込み方）。
参照解: 溝をメッシュ化した有限要素法の解（../25_fem_groove/fem_groove_fields_h0.005.npz の geometry。要素寸法 5 mm）。
誤差の領域: 観測格子 81 x 88 点のうち、音源から 0.05 m 以内を除く（25_fem_groove/run_fem_groove.py の "all" と同じ）。

出力 / outputs: local_groove_fem.csv、local_groove_fem_field_h0.005.npy
実行 / run: python run_local_groove_fem.py   （要素寸法 5 mm、108 万節点。メモリ 約 4 GB）
"""
import os, sys, time, resource
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
HERE = os.path.dirname(os.path.abspath(__file__)); REV = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(REV, "common"))
import groove_bem_compare as gc
import fem_structured as fs

h = 0.005
f = np.load(os.path.join(REV, "25_fem_groove", "fem_groove_fields_h0.005.npz"))
ox, oy = f["obs_x"], f["obs_y"]; XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
mask = np.hypot(pts[:, 0], pts[:, 1]) > 0.05
ref = np.ravel(f["geometry"])
def err(p):
    return np.linalg.norm((np.ravel(p) - ref)[mask]) / np.linalg.norm(ref[mask]) * 100
print("check (stored fields): rigid %.2f, prop %.2f, 3k %.2f" % (err(f["rigid"]), err(f["prop"]), err(f["ext3k"])), flush=True)

t0 = time.perf_counter()
fm = fs.FemModel(h); A = fm.base_matrix(); b = fm.rhs()
r = fm.refl; xs = fm.x[r]; Srr = fm.Sb[np.ix_(r, r)]
is_open = np.mod(xs + gc.L / 2 - gc.X0, gc.T) < gc.W - 1e-9
beta = np.where(is_open, -1j * np.tan(gc.K * gc.H), 0.0)
blk = (-1j * fm.k * (Srr @ sp.diags(beta))).tocoo()
A = (A + sp.csc_matrix((blk.data, (r[blk.row], r[blk.col])), shape=A.shape)).tocsc()
print("nodes %d, reflector nodes %d, open nodes %d, assemble %.1f s" % (fm.n, len(r), int(is_open.sum()), time.perf_counter() - t0), flush=True)
t0 = time.perf_counter(); lu = splu(A, permc_spec="MMD_AT_PLUS_A"); tf = time.perf_counter() - t0
p = lu.solve(b); res = np.linalg.norm(A @ p - b) / np.linalg.norm(b)
fl = fm.sample(p, ox, oy); e = err(fl)
mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print("local tube model: error %.2f %%, factor %.1f s, peak memory %.2f GB, residual %.1e" % (e, tf, mem, res), flush=True)
np.save(os.path.join(HERE, "local_groove_fem_field_h0.005.npy"), fl)
open(os.path.join(HERE, "local_groove_fem.csv"), "w").write(
    "h_m,model,beta_open_imag,nodes,error_percent,factor_s,peak_memory_GB,residual\n%g,local_tube,%.4f,%d,%.2f,%.1f,%.2f,%.1e\n" % (h, beta[is_open][0].imag, fm.n, e, tf, mem, res))
