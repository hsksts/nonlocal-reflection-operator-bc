# -*- coding: utf-8 -*-
"""
make_fig_aux_v2.py
==================
Auxiliary figures of the paper: |Cr| matrices, the diagonal of Cr, the
M-convergence sweep and the singular-value spectrum of F_Gamma.
Same design as the composite field figures (make_fig_composite_5x2_rev5.py):
fixed canvas equal to the LaTeX display size, absolute font size, STIX
fonts, savefig.bbox="standard" and an overflow check before saving.
Panel sub-labels (a), (b), ... are added on the LaTeX side, not here.

Canvas sizes [in]:
  |Cr| panels          : 2.26 x 2.12  (three panels side by side)
  column-width figures : 3.23 x 2.45  (0.95 * columnwidth)

Inputs (cfg.OUTPUT_DIR):
  Cr_case1_M035.npy / Cr_case2_M035.npy   |Cr| matrices (M=35)
  Cr_case1_M200.npy / Cr_case2_M200.npy   Cr diagonal (M=200, smooth curve)
  bem_sweep_fixed.csv, fem_sweep_fixed.csv  convergence sweep
  (singular values of F_Gamma are generated internally: M=80, Nb=120/801)
  Missing inputs are skipped with a warning.

Outputs (cfg.OUTPUT_DIR, .eps and .pdf):
  Cr_case1, Cr_scatter_mode_expansion, Cr_diagonal,
  convergence_sweep, singular_values_F

Run:
  python make_fig_aux_v2.py            # production
  python make_fig_aux_v2.py --demo     # synthetic data, layout check only
"""

import os
import sys
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

# =============================================================================
# Common settings (STIX fonts, absolute font size, guard against rcParams
# changes made by other modules)
# =============================================================================
FS = 8
_RC = {
    "savefig.bbox":     "standard",
    "font.family":      "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size":        FS,
    "axes.labelsize":   FS,
    "xtick.labelsize":  FS,
    "ytick.labelsize":  FS,
    "legend.fontsize":  FS - 0.5,
    "axes.titlesize":   FS,
}
plt.rcParams.update(_RC)

# Canvas sizes [in] (= LaTeX display size)
FIG3_W, FIG3_H = 2.26, 2.12      # 0.32*linewidth ~ 2.26 in (three panels in a row)
COL_W,  COL_H  = 3.23, 2.45      # 0.95*columnwidth ~ 3.23 in

SAVE_FMT = ("eps", "pdf")
DEMO = "--demo" in sys.argv

if not DEMO:
    import sim_config as cfg
    K_ACOUSTIC = cfg.K
    LAM        = cfg.LAM
    L_REFL     = cfg.REFLECTOR_LENGTH
    OUT_DIR    = cfg.OUTPUT_DIR
    def cr_path(label, m): return cfg.cr_path(label, m)
else:
    K_ACOUSTIC = 2*np.pi*1500.0/343.5
    LAM        = 343.5/1500.0
    L_REFL     = 4.0
    OUT_DIR    = "results_demo"
    def cr_path(label, m): return f"__demo_no_file_{label}_{m}"

SBP = 2*L_REFL/LAM      # space-bandwidth product 2L/lambda ~ 35


# =============================================================================
# Save with overflow check
# =============================================================================
def save_and_check(fig, stem):
    plt.rcParams.update(_RC)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    ov = [max(0.0, -tb.x0), max(0.0, -tb.y0),
          max(0.0, tb.x1 - w), max(0.0, tb.y1 - h)]
    flag = "  [warning] content outside canvas L/B/R/T = " + str(['%.3f' % v for v in ov]) \
           if max(ov) > 0.005 else "  canvas OK"
    os.makedirs(OUT_DIR, exist_ok=True)
    for fmt in SAVE_FMT:
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{fmt}"))
    plt.close(fig)
    print(f"  {stem}: saved{flag}")


# =============================================================================
# |Cr| matrix (one EPS per case, no title or sub-label inside the image)
# =============================================================================
def make_fig3(Cr, stem):
    plt.rcParams.update(_RC)
    M  = Cr.shape[0]
    kg = 2*np.pi*np.linspace(-1/LAM, 1/LAM, M)
    ext = [kg[0], kg[-1], kg[-1], kg[0]]           # origin="upper"

    fig = plt.figure(figsize=(FIG3_W, FIG3_H))
    ax  = fig.add_axes([0.20, 0.19, 0.555, 0.76])
    im  = ax.imshow(np.abs(Cr), extent=ext, aspect="equal", cmap="Reds",
                    vmin=0, vmax=1.0, origin="upper", interpolation="nearest")
    # dashed lines at |k_Gamma| = k mark the propagating / evanescent boundary
    for kv in (K_ACOUSTIC, -K_ACOUSTIC):
        ax.axhline(kv, color="0.55", lw=0.6, ls="--")
        ax.axvline(kv, color="0.55", lw=0.6, ls="--")
    ax.set_xlabel(r"Incident $k_{\Gamma}'$ (rad/m)", labelpad=2)
    ax.set_ylabel(r"Reflected $k_{\Gamma}$ (rad/m)", labelpad=1)
    ax.tick_params(length=2)

    cax = fig.add_axes([0.775, 0.19, 0.04, 0.76])
    cb  = fig.colorbar(im, cax=cax)
    cb.set_label(r"$|C_{\mathrm{r}}|$", fontsize=FS)
    cb.set_ticks([0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=FS, length=2)
    save_and_check(fig, stem)


# =============================================================================
# Diagonal |Cr(k_Gamma, k_Gamma)| for both cases
# =============================================================================
def make_fig4(Cr_dict):
    """Diagonal of Cr; same canvas as the |Cr| matrix panels."""
    plt.rcParams.update(_RC)
    fig = plt.figure(figsize=(FIG3_W, FIG3_H))
    ax  = fig.add_axes([0.175, 0.185, 0.79, 0.775])

    styles = {"case1": dict(color="#1f77b4", ls="-",
                            label="Case 1 (specular)"),
              "case2": dict(color="#d62728", ls="--",
                            label="Case 2 (periodic slit)")}
    for label, Cr in Cr_dict.items():
        M  = Cr.shape[0]
        kg = 2*np.pi*np.linspace(-1/LAM, 1/LAM, M)
        ax.plot(kg, np.abs(np.diag(Cr)), lw=1.2, **styles[label])

    for kv in (K_ACOUSTIC, -K_ACOUSTIC):
        ax.axvline(kv, color="0.55", lw=0.7, ls=":")
    ax.axhline(1.0, color="lightgray", lw=0.6)
    ax.set_xlim(-1.1*K_ACOUSTIC, 1.1*K_ACOUSTIC)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel(r"Wavenumber $k_{\Gamma}$ (rad/m)", labelpad=2)
    ax.set_ylabel(r"$|C_{\mathrm{r}}(k_{\Gamma},k_{\Gamma})|$", labelpad=2)
    ax.tick_params(length=2)
    ax.legend(framealpha=0.9, loc="lower center", fontsize=FS-1.5,
              handlelength=1.6, borderpad=0.3)
    ax.grid(True, ls=":", color="0.85")
    save_and_check(fig, "Cr_diagonal")


# =============================================================================
# M-convergence sweep (from bem/fem_sweep_fixed.csv)
# =============================================================================
def _read_sweep_csv(path):
    """CSV -> {column name: np.array}; empty eps cells become NaN."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.reader(f))
    head = rows[0]
    cols = {h: [] for h in head}
    for r in rows[1:]:
        for h, v in zip(head, r):
            cols[h].append(float(v) if v not in ("", None) else np.nan)
    return {h: np.array(v) for h, v in cols.items()}


def make_fig7(bem_csv, fem_csv):
    plt.rcParams.update(_RC)
    fig = plt.figure(figsize=(COL_W, COL_H))
    ax  = fig.add_axes([0.13, 0.16, 0.84, 0.80])

    series = [(bem_csv, "case1_eps_cx", "BEM, Case 1 (specular)",
               dict(color="#1f77b4", ls="-",  marker="o", mfc="#1f77b4")),
              (bem_csv, "case2_eps_cx", "BEM, Case 2 (periodic slit)",
               dict(color="#1f77b4", ls="--", marker="s", mfc="white")),
              (fem_csv, "case1_eps_cx", "FEM, Case 1 (specular)",
               dict(color="#d62728", ls="-",  marker="^", mfc="#d62728")),
              (fem_csv, "case2_eps_cx", "FEM, Case 2 (periodic slit)",
               dict(color="#d62728", ls="--", marker="D", mfc="white"))]
    for csv_d, colname, lab, st in series:
        if csv_d is None or colname not in csv_d:
            continue
        m, e = csv_d["M"], csv_d[colname]*100
        ok = ~np.isnan(e)
        ax.plot(m[ok], e[ok], lw=1.0, ms=3.5, label=lab, **st)

    ax.axvline(SBP, color="k", lw=1.0, ls="--")   # same style as the singular-value figure
    ax.text(SBP*1.05, ax.get_ylim()[1]*0.92 if ax.get_ylim()[1] > 0 else 40,
            rf"$2L/\lambda\approx{SBP:.0f}$", fontsize=FS-1, color="k")
    ax.set_xlabel(r"Number of spectral bins $M$", labelpad=2)
    ax.set_ylabel(r"Relative $L^{2}$ error $\varepsilon_{L^{2}}$ (%)",
                  labelpad=2)
    ax.tick_params(length=2)
    ax.legend(framealpha=0.9)
    ax.grid(True, ls=":", color="0.85")
    save_and_check(fig, "convergence_sweep")


# =============================================================================
# Singular-value spectrum of F_Gamma (generated internally, no input needed)
# =============================================================================
def make_fig8(M=80, Nb_list=(120, 801)):
    plt.rcParams.update(_RC)
    fig = plt.figure(figsize=(COL_W, COL_H))
    ax  = fig.add_axes([0.16, 0.16, 0.81, 0.80])

    kg = 2*np.pi*np.linspace(-1/LAM, 1/LAM, M)
    styles = {120: dict(color="#1f77b4", ls="-",  marker="o", ms=2.5,
                        label=r"BEM ($N_{\mathrm{b}}=120$)"),
              801: dict(color="#d62728", ls="--", marker="^", ms=2.5,
                        label=r"FEM ($N_{\mathrm{b}}=801$)")}
    for Nb in Nb_list:
        x = np.linspace(-L_REFL/2, L_REFL/2, Nb)      # uniform sampling (sqrt(w) is a constant factor, no effect on the normalized spectrum)
        F = np.exp(-1j*np.outer(kg, x))
        s = np.linalg.svd(F, compute_uv=False)
        ax.semilogy(np.arange(1, M+1), s/s[0], lw=0.9, **styles[Nb])

    ax.axvline(SBP, color="k", lw=1.0, ls="--")
    # EPS does not support transparency (alpha falls back to opaque), so the
    # region is shaded with an explicit light grey at zorder=0 behind the data.
    ax.axvspan(SBP, M, facecolor="0.92", edgecolor="none", zorder=0)
    ax.annotate(rf"$2L/\lambda\approx{SBP:.0f}$",
                xy=(SBP, 1e-7), xytext=(SBP*0.45, 1e-9),
                fontsize=FS-1, arrowprops=dict(arrowstyle="->", lw=0.6))
    # The curves reach the floor (1e-15) near i ~ 62, so the label is placed
    # to the right of that, at mid height.
    txt_region = ax.text(0.87, 0.55, "rank-deficient\nregion",
                         transform=ax.transAxes, fontsize=FS-1.5,
                         color="0.35", style="italic", ha="center", zorder=1)
    ax.set_xlim(0, M)
    ax.set_ylim(1e-16, 3)
    ax.set_xlabel(r"Singular value index $i$", labelpad=2)
    ax.set_ylabel(r"Normalized singular value $\sigma_{i}/\sigma_{1}$",
                  labelpad=1)
    ax.tick_params(length=2)
    ax.legend(framealpha=0.9, loc="upper right")
    ax.grid(True, ls=":", color="0.85")

    # --- automatic check: annotation text vs. data curves overlap ---
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    bb = txt_region.get_window_extent(ren)
    n_overlap = 0
    for line in ax.get_lines():
        xy = ax.transData.transform(np.column_stack(line.get_data()))
        n_overlap += int(np.sum((xy[:, 0] > bb.x0) & (xy[:, 0] < bb.x1) &
                                (xy[:, 1] > bb.y0) & (xy[:, 1] < bb.y1)))
    if n_overlap:
        print(f"  [warning] 'rank-deficient region' label overlaps data curves at {n_overlap} points"
              " -> adjust its position")
    else:
        print("  annotation / curve overlap: none")
    save_and_check(fig, "singular_values_F")


# =============================================================================
# Synthetic data for --demo
# =============================================================================
def _demo_Cr(M, scatter=False):
    Cr = np.eye(M, dtype=complex)
    if scatter:
        kg = 2*np.pi*np.linspace(-1/LAM, 1/LAM, M)
        dk = kg[1]-kg[0]
        shift = int(round(2*np.pi/0.20/dk))          # side bands at +-2*pi/T
        np.fill_diagonal(Cr, 0.45+0.1*np.cos(kg/K_ACOUSTIC*2))
        for s in (+shift, -shift):
            idx = np.arange(max(0, -s), min(M, M-s))
            Cr[idx+s, idx] = 0.35
    return Cr


def _demo_csv():
    Ms = np.array([5, 20, 35, 50, 100, 150, 200])
    def mk(floor, start):
        e2 = floor + (start-floor)*np.exp(-(Ms-5)/18.0) \
             + 0.15*np.sin(Ms/17.0)*(Ms > 50)
        return np.maximum(e2, floor)/100.0
    return ({"M": Ms, "case1_eps_cx": np.full_like(Ms, 2.6, float)/100,
             "case2_eps_cx": mk(2.1, 42)},
            {"M": Ms, "case1_eps_cx": np.full_like(Ms, 6.0, float)/100,
             "case2_eps_cx": mk(6.0, 41)})


# =============================================================================
# Main
# =============================================================================
def main():
    print(f"[make_fig_aux_v2] output dir: {OUT_DIR}/  (demo={DEMO})")

    # |Cr| matrices (M=35)
    for label, stem, scatter in [("case1", "Cr_case1", False),
                                 ("case2", "Cr_scatter_mode_expansion", True)]:
        p = cr_path(label, 35)
        if os.path.exists(p):
            make_fig3(np.load(p).astype(complex), stem)
        elif DEMO:
            make_fig3(_demo_Cr(35, scatter), stem)
        else:
            print(f"  [skip] {p} missing (generate M=35 with cr_builder)")

    # Cr diagonal (M=200)
    Cr_dict = {}
    for label, scatter in [("case1", False), ("case2", True)]:
        p = cr_path(label, 200)
        if os.path.exists(p):
            Cr_dict[label] = np.load(p).astype(complex)
        elif DEMO:
            Cr_dict[label] = _demo_Cr(200, scatter)
    if Cr_dict:
        make_fig4(Cr_dict)
    else:
        print("  [skip] Cr_diagonal (no Cr with M=200)")

    # Convergence sweep
    if DEMO:
        bem_csv, fem_csv = _demo_csv()
    else:
        bem_csv = _read_sweep_csv(os.path.join(OUT_DIR, "bem_sweep_fixed.csv"))
        fem_csv = _read_sweep_csv(os.path.join(OUT_DIR, "fem_sweep_fixed.csv"))
    if bem_csv is not None or fem_csv is not None:
        make_fig7(bem_csv, fem_csv)
    else:
        print("  [skip] convergence_sweep (no sweep CSV)")

    # Singular values of F_Gamma (no input needed)
    make_fig8()

    print("[done]")


if __name__ == "__main__":
    main()
