# -*- coding: utf-8 -*-
"""make_figure.py : check_case2_1000Hz.py の結果を図にする（case2_1000Hz_check.png）"""
import os, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "case2_frequency_sweep.csv"), encoding="utf-8")))
def col(L, key):
    r = [x for x in rows if float(x["L_m"]) == L]
    return np.array([float(x["freq_Hz"]) for x in r]), np.array([float(x[key]) for x in r])
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1.6, 1, 1], "wspace": 0.45})
f4, e4 = col(4.0, "error_vs_infinite_percent"); _, w4 = col(4.0, "error_vs_windowed_percent"); f16, e16 = col(16.0, "error_vs_infinite_percent")
a = ax[0]
a.plot(f4, e4, "o-", color="C3", label="L = 4 m, against infinite reference")
a.plot(f16, e16, "s-", color="C0", label="L = 16 m, against infinite reference")
a.plot(f4, w4, "^--", color="0.4", label="L = 4 m, against windowed reference")
a.axvline(857.5, color="k", lw=0.8, ls=":"); a.text(1150, 15.5, "dotted line: first diffraction order\npropagates above 857.5 Hz", fontsize=7.5, va="top", ha="left")
a.set_xlabel("Frequency (Hz)"); a.set_ylabel("Relative error (%)"); a.set_ylim(0, 21); a.set_xlim(380, 2050); a.legend(frameon=False, fontsize=7.5, loc="upper right")
a.set_title("Case 2, operator (propagating support), BEM", loc="left", fontsize=9)
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
sp = np.load(os.path.join(HERE, "outside_field_1000Hz_specular.npy")); di = np.load(os.path.join(HERE, "outside_field_1000Hz_diffracted.npy"))
vm = np.abs(di).max()
for a, d, t in ((ax[1], sp, "specular order"), (ax[2], di, "diffracted orders")):
    im = a.pcolormesh(ox, oy, np.abs(d), vmin=0, vmax=vm, cmap="viridis", shading="auto")
    a.set_title("1000 Hz, incidence at |x| > 2 m:\n" + t, loc="left", fontsize=9); a.set_xlabel("x (m)"); a.set_aspect("equal")
ax[1].set_ylabel("y (m)"); fig.colorbar(im, ax=ax[1:], label="|p| (Pa)", shrink=0.8)
fig.savefig(os.path.join(HERE, "case2_1000Hz_check.png"), dpi=200, bbox_inches="tight")
