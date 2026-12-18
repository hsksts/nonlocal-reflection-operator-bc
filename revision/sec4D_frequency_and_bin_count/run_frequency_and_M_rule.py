# -*- coding: utf-8 -*-
"""
run_frequency_and_M_rule.py
===========================
査読者1-2・1-3: (a) 周波数の掃引（1 波長あたりの要素数を固定）、(b) M >~ 2L/lambda 則の確認。
原稿の境界要素法の設定（開いた線分）。Case 2 の参照解は無限周期面の厳密な合成。
モードマッチングの打ち切り次数は 6（3000 Hz で伝搬する ±3 次まで含めるため）。
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import paper_setup as ps
ps.N_ORD = 6
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
ELEM_PER_LAM = 10

rows = ["study,freq_Hz,L_m,Nb,M,M_over_2L_lambda,case1_vs_image_percent,case2_vs_exact_infinite_percent"]
fres, mres, refs = {}, {}, {}
def ref2(pb):
    key = pb.f
    if key not in refs:
        refs[key] = ps.ref_slit(pb, ox, oy).ravel()
    return refs[key]

# (a) 周波数の掃引
for L in [4.0, 16.0]:
    for f in [500.0, 1000.0, 1500.0, 2000.0, 3000.0]:
        pb = ps.Problem(freq=f, L=L)
        Nb = int(np.ceil(ELEM_PER_LAM * L / pb.lam)); M = int(round(6 * 2 * L / pb.lam))
        Cr, grid = ps.cr_case2(pb, M)
        e1 = ps.rel(ps.solve_segment(pb, Nb, None, None, pts), ps.ref_rigid(pb, pts))
        e2 = ps.rel(ps.solve_segment(pb, Nb, Cr, grid, pts), ref2(pb))
        fres[(L, f)] = (e1, e2)
        rows.append(f"frequency,{f:.0f},{L},{Nb},{M},6.00,{e1:.2f},{e2:.2f}"); print(rows[-1], flush=True)

# (b) M 則: 横軸を M / (2L/lambda) に規格化
ratios = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0]
for f, L in [(1500.0, 2.0), (1500.0, 4.0), (1500.0, 8.0), (750.0, 4.0), (3000.0, 4.0)]:
    pb = ps.Problem(freq=f, L=L); Nb = int(np.ceil(ELEM_PER_LAM * L / pb.lam))
    for r in ratios:
        M = max(3, int(round(r * 2 * L / pb.lam)))
        Cr, grid = ps.cr_case2(pb, M)
        e2 = ps.rel(ps.solve_segment(pb, Nb, Cr, grid, pts), ref2(pb))
        mres[(f, L, r)] = e2
        rows.append(f"M_rule,{f:.0f},{L},{Nb},{M},{r:.2f},,{e2:.2f}")
    print(f, L, [round(mres[(f, L, r)], 1) for r in ratios], flush=True)
open(os.path.join(HERE, "frequency_and_M_rule.csv"), "w").write("\n".join(rows) + "\n")

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
fs = [500.0, 1000.0, 1500.0, 2000.0, 3000.0]
for L, ls in [(4.0, "-"), (16.0, "--")]:
    ax[0].plot(fs, [fres[(L, f)][0] for f in fs], "C0o" + ls, label=f"Case 1 (rigid), L = {L:.0f} m")
    ax[0].plot(fs, [fres[(L, f)][1] for f in fs], "C3s" + ls, label=f"Case 2 (slit), L = {L:.0f} m")
ax[0].set_xlabel("frequency [Hz]"); ax[0].set_ylabel("relative $L^2$ error [%]"); ax[0].set_yscale("log")
ax[0].set_title(f"(a) Frequency sweep ({ELEM_PER_LAM} elements per wavelength)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which="both")
for f, L in [(1500.0, 2.0), (1500.0, 4.0), (1500.0, 8.0), (750.0, 4.0), (3000.0, 4.0)]:
    ax[1].semilogy(ratios, [mres[(f, L, r)] for r in ratios], "o-", label=f"{f:.0f} Hz, L = {L:.0f} m (2L/$\\lambda$ = {2*L*f/ps.C0:.0f})")
ax[1].axvline(1, color="k", ls=":", lw=0.8)
ax[1].set_xlabel("M / (2L/$\\lambda$)"); ax[1].set_ylabel("Case 2 error [%]")
ax[1].set_title("(b) Spectral bin count normalized by the space-bandwidth product"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which="both")
plt.tight_layout(); fig.savefig(os.path.join(HERE, "frequency_and_M_rule.png"))
