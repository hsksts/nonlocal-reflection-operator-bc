# -*- coding: utf-8 -*-
"""
plot_sweep_fixed.py
===================
Plot the BEM/FEM M-sweep convergence curves (Fig. 6 of the paper) in a
single figure.

Run:  python plot_sweep_fixed.py   (after both sweep scripts have written
their CSV files; a partially finished sweep is plotted up to the last M
present in the CSV)

Inputs
  results/bem_sweep_fixed.csv   (written by bem_solver_v2_sweep_fixed.py)
  results/fem_sweep_fixed.csv   (written by fem_solver_v2_sweep_fixed.py)
  CSV columns: M, case1_eps_cx, case1_eps_mag, case2_eps_cx, case2_eps_mag

Outputs
  results/convergence_sweep.pdf / .png / .eps

Style
  BEM = blue, FEM = red / Case 1 = solid line, filled markers,
  Case 2 = dashed line, open markers.  Vertical axis: relative L2 error,
  horizontal axis: M, with a dotted line at 2L/lambda ~ 35.

Error type
  ERR_KIND = "cx"  : complex-field L2 error (as defined in the paper)
  ERR_KIND = "mag" : magnitude-based error (diagnostic)
  Only one kind is plotted at a time; the default is "cx".
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

import sim_config as cfg

ERR_KIND = "cx"       # "cx" (complex field) or "mag" (magnitude)
SAVE_DIR = cfg.OUTPUT_DIR


def _read_sweep_csv(path, err_kind):
    """Read the sweep CSV and return {case_label: [(M, eps), ...]}."""
    if not os.path.exists(path):
        print(f"  [warn] CSV not found: {path}")
        return {}
    out = {"case1": [], "case2": []}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        col1 = f"case1_eps_{err_kind}"
        col2 = f"case2_eps_{err_kind}"
        for row in reader:
            try:
                M = int(float(row["M"]))
            except (KeyError, ValueError):
                continue
            for case, col in [("case1", col1), ("case2", col2)]:
                v = row.get(col, "")
                if v not in ("", None):
                    try:
                        out[case].append((M, float(v)))
                    except ValueError:
                        pass
    for c in out:
        out[c].sort(key=lambda t: t[0])
    return out


STYLES = {
    ("BEM", "case1"): dict(color="#2166ac", marker="o", linestyle="-",
                           markerfacecolor="#2166ac", markeredgecolor="#2166ac",
                           markersize=7, linewidth=1.8,
                           label="BEM, Case 1 (specular)"),
    ("BEM", "case2"): dict(color="#2166ac", marker="s", linestyle="--",
                           markerfacecolor="white", markeredgecolor="#2166ac",
                           markersize=7, linewidth=1.8, markeredgewidth=1.5,
                           label="BEM, Case 2 (periodic slit)"),
    ("FEM", "case1"): dict(color="#d6604d", marker="^", linestyle="-",
                           markerfacecolor="#d6604d", markeredgecolor="#d6604d",
                           markersize=7, linewidth=1.8,
                           label="FEM, Case 1 (specular)"),
    ("FEM", "case2"): dict(color="#d6604d", marker="D", linestyle="--",
                           markerfacecolor="white", markeredgecolor="#d6604d",
                           markersize=7, linewidth=1.8, markeredgewidth=1.5,
                           label="FEM, Case 2 (periodic slit)"),
}


def main():
    bem = _read_sweep_csv(os.path.join(SAVE_DIR, "bem_sweep_fixed.csv"), ERR_KIND)
    fem = _read_sweep_csv(os.path.join(SAVE_DIR, "fem_sweep_fixed.csv"), ERR_KIND)

    fig, ax = plt.subplots(figsize=(6.2, 4.4))

    for solver, data in [("BEM", bem), ("FEM", fem)]:
        for case in ["case1", "case2"]:
            pts = data.get(case, [])
            if not pts:
                continue
            Ms = [m for m, e in pts]
            eps = [e * 100.0 for m, e in pts]   # in percent
            ax.plot(Ms, eps, **STYLES[(solver, case)])

    # 2L/lambda threshold
    twoL_over_lam = 2.0 * cfg.REFLECTOR_LENGTH / cfg.LAM
    ax.axvline(twoL_over_lam, color="gray", linestyle=":", linewidth=1.2)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(0, ymax)   # linear axis starts at 0
    ax.text(twoL_over_lam*1.03, ymax*0.9,
            r"$2L/\lambda \approx %.0f$" % twoL_over_lam,
            color="gray", fontsize=10, rotation=0, va="top")

    ax.set_xlabel(r"Number of spectral bins $M$")
    ylabel = (r"Relative $L^2$ error $\varepsilon_{L^2}$ (%)"
              if ERR_KIND == "cx"
              else r"Relative $L^2$ error, magnitude (%)")
    ax.set_ylabel(ylabel)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    plt.tight_layout()

    os.makedirs(SAVE_DIR, exist_ok=True)
    fp_pdf = os.path.join(SAVE_DIR, "convergence_sweep.pdf")
    fp_png = os.path.join(SAVE_DIR, "convergence_sweep.png")
    fp_eps = os.path.join(SAVE_DIR, "convergence_sweep.eps")
    fig.savefig(fp_pdf, bbox_inches="tight")
    fig.savefig(fp_png, dpi=160, bbox_inches="tight")
    fig.savefig(fp_eps, format="eps", bbox_inches="tight")   # for direct inclusion in LaTeX
    print(f"  [fig] → {fp_pdf}")
    print(f"  [fig] → {fp_png}")
    print(f"  [fig] → {fp_eps}")

    # Print a numerical summary
    print(f"\n  convergence summary (eps_{ERR_KIND}):")
    for solver, data in [("BEM", bem), ("FEM", fem)]:
        for case in ["case1", "case2"]:
            pts = data.get(case, [])
            if pts:
                s = ", ".join(f"M{m}:{e*100:.1f}%" for m, e in pts)
                print(f"    {solver} {case}: {s}")
    plt.show()


if __name__ == "__main__":
    main()
