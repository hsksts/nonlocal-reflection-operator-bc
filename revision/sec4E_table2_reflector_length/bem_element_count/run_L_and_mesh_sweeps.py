# -*- coding: utf-8 -*-
"""
run_L_and_mesh_sweeps.py
========================
査読者1-3（誤差要因の分離）: 原稿の境界要素法の設定（開いた線分）で、
(a) 反射体長さ L の掃引、(b) 要素数 N_b の掃引 を行う。Case 1（剛）と Case 2（スリット）。
参照解は無限境界の厳密な合成（run_baseline_check.py が保存した ref_case2_exact_infinite.npy と鏡像法）。
原稿の公開参照解（ref_case2.npy）との差も併記する。
Reviewer 1-3: reflector-length and mesh sweeps in the manuscript's BEM setting.
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
import paper_setup as ps
D = os.path.join(HERE, "..", "..", "common", "published_data")
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 175)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
pb0 = ps.Problem()
r1 = ps.ref_rigid(pb0, pts)
r2 = np.load(os.path.join(HERE, "..", "bem_reflector_length", "ref_case2_infinite.npy")).ravel()
r2p = np.load(os.path.join(HERE, "ref_case2_submitted_v1.0.npy")).ravel()   # data/ref_case2.npy of the tag v1.0-jasa-submission (windowed reference)
hgt = (pts[:, 1] - ps.Y_BC) / pb0.lam
zones = {"all": hgt > 0, "center": (np.abs(pts[:, 0]) < 1) & (pts[:, 1] < 0) & (hgt >= 1)}

rows = ["sweep,L_m,Nb,M,zone,case1_vs_image,case2_vs_exact_infinite,case2_vs_published_reference"]
resL, resN = {}, {}
for L in [2.0, 4.0, 8.0, 16.0, 32.0]:
    pb = ps.Problem(L=L); Nb, M = int(30 * L), int(50 * L)
    Cr, grid = ps.cr_case2(pb, M)
    f1 = ps.solve_segment(pb, Nb, None, None, pts); f2 = ps.solve_segment(pb, Nb, Cr, grid, pts)
    for z, m in zones.items():
        e = (ps.rel(f1, r1, m), ps.rel(f2, r2, m), ps.rel(f2, r2p, m)); resL[(L, z)] = e
        rows.append(f"length,{L},{Nb},{M},{z},{e[0]:.2f},{e[1]:.2f},{e[2]:.2f}")
    print(rows[-2], rows[-1], sep="\n", flush=True)
Cr, grid = ps.cr_case2(pb0, 200)
for Nb in [40, 60, 120, 240, 480, 960]:
    f1 = ps.solve_segment(pb0, Nb, None, None, pts); f2 = ps.solve_segment(pb0, Nb, Cr, grid, pts)
    for z, m in zones.items():
        e = (ps.rel(f1, r1, m), ps.rel(f2, r2, m), ps.rel(f2, r2p, m)); resN[(Nb, z)] = e
        rows.append(f"mesh,4.0,{Nb},200,{z},{e[0]:.2f},{e[1]:.2f},{e[2]:.2f}")
    print(rows[-2], rows[-1], sep="\n", flush=True)
open(os.path.join(HERE, "L_and_mesh_sweeps.csv"), "w").write("\n".join(rows) + "\n")

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
Ls = [2.0, 4.0, 8.0, 16.0, 32.0]; Ns = [40, 60, 120, 240, 480, 960]
labs = ["Case 1 vs image source", "Case 2 vs exact infinite reference", "Case 2 vs published reference"]
for z, ls in [("all", "-"), ("center", "--")]:
    for j, c in enumerate(["C0", "C3", "C7"]):
        ax[0].loglog(Ls, [resL[(L, z)][j] for L in Ls], c + "o" + ls, label=f"{labs[j]} ({z})")
        ax[1].loglog(Ns, [resN[(N, z)][j] for N in Ns], c + "o" + ls, label=f"{labs[j]} ({z})")
ax[0].set_xlabel("reflector length L [m]  ($N_b$ = 30 L, M = 50 L)"); ax[1].set_xlabel("boundary elements $N_b$  (L = 4 m, M = 200)")
for a, t in zip(ax, ["(a) Reflector-length sweep", "(b) Mesh sweep"]):
    a.set_ylabel("relative $L^2$ error [%]"); a.set_title(t); a.grid(alpha=0.3, which="both")
ax[0].legend(fontsize=7); ax[0].set_xticks(Ls); ax[0].set_xticklabels([str(int(L)) for L in Ls])
plt.tight_layout(); fig.savefig(os.path.join(HERE, "L_and_mesh_sweeps.png"))
