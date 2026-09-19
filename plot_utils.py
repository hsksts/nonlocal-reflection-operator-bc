"""
plot_utils.py
=============
Publication-style plotting helpers shared by the BEM and FEM scripts.

Conventions
  - each figure is saved as a separate file (PDF + EPS)
  - field_vmax is shared by BEM, FEM and the reference solution
    (98th percentile of the reference field)
  - diff_vmax for the error maps is computed once by postprocess.py
    over all solver/case pairs and passed in
  - titles and labels are in English for the paper

This module is imported by the solver and post-processing scripts; it is
not meant to be run directly.
"""

import os
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import sim_config as cfg

# =============================================================================
# Global style
# =============================================================================
plt.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 12,
    "axes.labelsize"   : 13,
    "axes.titlesize"   : 12,
    "xtick.labelsize"  : 11,
    "ytick.labelsize"  : 11,
    "legend.fontsize"  : 11,
    "figure.dpi"       : 200,
    "savefig.dpi"      : 300,
    "savefig.bbox"     : "tight",
})

CMAP_FIELD = "Reds"
CMAP_DIFF  = "Blues"

CASE_DISPLAY = {
    "case1": "Case 1 (specular reflector)",
    "case2": "Case 2 (periodic-slit reflector)",
}
SOLVER_DISPLAY = {
    "BEM"              : "BEM (Cr method)",
    "FEM"              : "FEM (Cr method)",
    "BEM_loc"          : "BEM (local impedance)",
    "FEM_loc"          : "FEM (local impedance)",
    "BEM_loc_tuned"    : "BEM (local, angle-tuned)",
    "FEM_loc_tuned"    : "FEM (local, angle-tuned)",
    "BEM_geom"         : "BEM (geometric)",            # legacy key, kept for backward compatibility
    "BEM_geom_slotted" : "BEM (geom: slotted plate)",
    "BEM_geom_pillar"  : "BEM (geom: pillar array)",
    "Ref"              : "Reference (mode-matching)",
}


# =============================================================================
# vmax helper
# =============================================================================
def get_unified_vmax(case_label: str, p_solver: np.ndarray) -> float:
    """
    Common field_vmax: 98th percentile of |ref_*.npy|.
    Falls back to the solver result if no reference field exists.
    """
    fname = f"ref_{case_label}.npy"
    if pathlib.Path(fname).exists():
        ref = np.abs(np.load(fname)).ravel()
        ref = ref[~np.isnan(ref)]
        if ref.size > 0:
            return float(np.percentile(ref, 98))
    p = np.abs(p_solver).ravel()
    p = p[~np.isnan(p)]
    return float(np.percentile(p, 98)) if p.size > 0 else 1.0


# =============================================================================
# Common axes setup
# =============================================================================
def _setup_field_ax(ax, ext, title, cbar_label, data, cmap, vmin, vmax):
    im = ax.imshow(data, origin="lower", extent=ext,
                   aspect="equal", cmap=cmap,
                   vmin=vmin, vmax=vmax, interpolation="bilinear")
    cb = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(cbar_label, fontsize=12)
    cb.locator = ticker.MaxNLocator(nbins=5)
    cb.update_ticks()
    ax.set_xlabel("$x$ (m)", labelpad=7)
    ax.set_ylabel("$y$ (m)", labelpad=7)
    ax.set_title(title, pad=12)
    ax.axhline(y=cfg.Y_BC, color="gray", linewidth=0.8,
               linestyle="--", alpha=0.6)
    ax.plot(cfg.SOURCE_POS[0], cfg.SOURCE_POS[1],
            "k*", markersize=7, zorder=5)
    return im


# =============================================================================
# Single field figure
# =============================================================================
def save_field_figure(p_data, obs_xx, obs_yy,
                      case_label, solver, vmax, save_dir,
                      M_freq=None, eps_L2=None):
    """Save a |p| field map as a single PDF."""
    ext      = [obs_xx[0], obs_xx[-1], obs_yy[0], obs_yy[-1]]
    case_str = CASE_DISPLAY.get(case_label, case_label)

    if solver == "Ref":
        title = f"Reference solution\n{case_str}"
    else:
        m_str   = f"$M = {M_freq}$" if M_freq is not None else ""
        eps_str = (f",  $\\varepsilon_{{L^2}} = {eps_L2:.3f}$"
                   if eps_L2 is not None else "")
        inner = f"{m_str}{eps_str}"
        # Omit the empty "()" when neither M nor eps is given
        paren = f"  ({inner})" if inner else ""
        title = (f"{SOLVER_DISPLAY.get(solver, solver)}"
                 f"{paren}\n{case_str}")

    fig, ax = plt.subplots(figsize=(5.0, 5.2))
    _setup_field_ax(ax, ext, title, "$|p|$",
                    np.abs(p_data), CMAP_FIELD, 0, vmax)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    # File names follow the LaTeX source conventions
    if solver == "Ref":
        fname = f"mode_matching_{case_label}.pdf"
    elif solver == "BEM":
        fname = f"bem_abs_{case_label}.pdf"
    elif solver == "FEM":
        fname = f"fem_abs_{case_label}.pdf"
    elif solver == "BEM_loc":
        fname = f"bem_loc_abs_{case_label}.pdf"
    elif solver == "FEM_loc":
        fname = f"fem_loc_abs_{case_label}.pdf"
    elif solver == "BEM_loc_tuned":
        fname = f"bem_loc_tuned_abs_{case_label}.pdf"
    elif solver == "FEM_loc_tuned":
        fname = f"fem_loc_tuned_abs_{case_label}.pdf"
    elif solver == "BEM_geom":
        fname = f"bem_geom_abs_{case_label}.pdf"
    elif solver == "BEM_geom_slotted":
        fname = f"bem_geom_slotted_abs_{case_label}.pdf"
    elif solver == "BEM_geom_pillar":
        fname = f"bem_geom_pillar_abs_{case_label}.pdf"
    else:
        fname = f"{solver.lower()}_{case_label}_field.pdf"
    _save(fig, save_dir, fname)
    plt.show()


# =============================================================================
# Error figure (diff_vmax supplied by the caller)
# =============================================================================
def save_diff_figure(p_data, p_ref, obs_xx, obs_yy,
                     case_label, solver, diff_vmax, save_dir,
                     eps_L2=None):
    """
    Save an error map |p - p_ref| as a single PDF.

    Parameters
    ----------
    diff_vmax : float
        Colorbar upper limit; postprocess.py computes one common value
        over all four solver/case pairs and passes it in.
    """
    ext      = [obs_xx[0], obs_xx[-1], obs_yy[0], obs_yy[-1]]
    case_str = CASE_DISPLAY.get(case_label, case_label)
    eps_str  = (f"$\\varepsilon_{{L^2}} = {eps_L2:.3f}$"
                if eps_L2 is not None else "")
    title = (f"{SOLVER_DISPLAY.get(solver, solver)}:  "
             f"$|p - p_{{\\mathrm{{ref}}}}|$  {eps_str}\n{case_str}")

    diff = np.abs(np.abs(p_data) - np.abs(p_ref))

    fig, ax = plt.subplots(figsize=(5.0, 5.2))
    _setup_field_ax(ax, ext, title,
                    "$|p - p_{\\mathrm{ref}}|$",
                    diff, CMAP_DIFF, 0, diff_vmax)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    # File names follow the LaTeX source conventions
    fname = f"abs_diff_{case_label}_{solver.lower()}.pdf"
    _save(fig, save_dir, fname)
    plt.show()


# =============================================================================
# Cr method vs local-impedance method comparison figure
# =============================================================================
def save_pair_diff_figure(p_a, p_b, obs_xx, obs_yy,
                          case_label, label_a, label_b,
                          diff_vmax, save_dir,
                          eps_L2=None,
                          fname_stem=None):
    """
    Save the magnitude difference |p_a - p_b| of two numerical solutions
    as a single PDF.

    Used to compare the Cr method (proposed) with the local-impedance
    method (conventional mesh).  A small difference supports the claim that
    the Cr method matches the accuracy of the conventional approach.

    Parameters
    ----------
    p_a, p_b : ndarray (Ny, Nx) complex
        The two fields to compare.
    label_a, label_b : str
        Labels used in the title and file name (keys of SOLVER_DISPLAY).
    diff_vmax : float
        Colorbar upper limit (computed externally so all pairs share it).
    eps_L2 : float, optional
        Relative L2 difference ||p_a - p_b|| / ||p_a|| (or ||p_b||),
        precomputed by the caller.
    fname_stem : str, optional
        File-name stem; default is "cr_vs_loc_{case}_{solver}.pdf".
    """
    ext      = [obs_xx[0], obs_xx[-1], obs_yy[0], obs_yy[-1]]
    case_str = CASE_DISPLAY.get(case_label, case_label)
    disp_a   = SOLVER_DISPLAY.get(label_a, label_a)
    disp_b   = SOLVER_DISPLAY.get(label_b, label_b)
    eps_str  = (f"  $\\varepsilon_{{L^2}} = {eps_L2:.3f}$"
                if eps_L2 is not None else "")
    title = (f"$|p_{{\\mathrm{{Cr}}}} - p_{{\\mathrm{{loc}}}}|$:  "
             f"{disp_a} vs {disp_b}{eps_str}\n{case_str}")

    diff = np.abs(np.abs(p_a) - np.abs(p_b))

    fig, ax = plt.subplots(figsize=(5.0, 5.2))
    _setup_field_ax(ax, ext, title,
                    "$|p_{\\mathrm{Cr}} - p_{\\mathrm{loc}}|$",
                    diff, CMAP_DIFF, 0, diff_vmax)
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    if fname_stem is None:
        # e.g. "BEM" + "BEM_loc" -> "cr_vs_loc_case1_bem.pdf"
        base = label_a.replace("_loc", "").lower()
        fname = f"cr_vs_loc_{case_label}_{base}.pdf"
    else:
        fname = f"{fname_stem}.pdf"
    _save(fig, save_dir, fname)
    plt.show()



# =============================================================================
def save_combined_sweep_figure(bem_sweep: dict, fem_sweep: dict,
                                save_dir: str,
                                Nb_bem: int = None,
                                Nb_fem: int = None) -> None:
    """
    Overlay the BEM and FEM M-sweep convergence curves in one figure.
    """
    # Styles
    # BEM: blue, filled markers / FEM: red, open markers
    # Case 1: solid line / Case 2: dashed line
    styles = {
        ("BEM", "case1"): dict(
            color="#2166ac", marker="o", linestyle="-",
            markerfacecolor="#2166ac", markeredgecolor="#2166ac",
            markersize=7, linewidth=1.8,
            label="BEM, Case 1 (specular)"),
        ("BEM", "case2"): dict(
            color="#2166ac", marker="s", linestyle="--",
            markerfacecolor="white", markeredgecolor="#2166ac",
            markersize=7, linewidth=1.8, markeredgewidth=1.5,
            label="BEM, Case 2 (periodic slit)"),
        ("FEM", "case1"): dict(
            color="#d6604d", marker="^", linestyle="-",
            markerfacecolor="#d6604d", markeredgecolor="#d6604d",
            markersize=7, linewidth=1.8,
            label="FEM, Case 1 (specular)"),
        ("FEM", "case2"): dict(
            color="#d6604d", marker="D", linestyle="--",
            markerfacecolor="white", markeredgecolor="#d6604d",
            markersize=7, linewidth=1.8, markeredgewidth=1.5,
            label="FEM, Case 2 (periodic slit)"),
    }

    # Plot
    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    plotted = False
    for label, pts in bem_sweep.items():
        mfs = [m for m, e in pts if e is not None and not np.isnan(e)]
        eps = [e for m, e in pts if e is not None and not np.isnan(e)]
        if mfs:
            st = styles.get(("BEM", label), {})
            ax.semilogy(mfs, eps, **st)
            plotted = True

    for label, pts in fem_sweep.items():
        mfs = [m for m, e in pts if e is not None and not np.isnan(e)]
        eps = [e for m, e in pts if e is not None and not np.isnan(e)]
        if mfs:
            st = styles.get(("FEM", label), {})
            ax.semilogy(mfs, eps, **st)
            plotted = True

    if not plotted:
        plt.close(fig)
        return

    # Axes, legend, title
    ax.set_title(
        "Convergence with respect to $M$",
        pad=10, fontsize=12)

    ax.set_xlabel("Number of wavenumber bins $M$", labelpad=7)
    ax.set_ylabel("Relative $L^2$ error  $\\varepsilon_{{L^2}}$", labelpad=7)

    # y axis: major ticks at 1x, 2x, 5x per decade (labelled), minor ticks
    # at 3,4,6,...,9 (unlabelled) so values can be read off easily.
    import matplotlib.ticker as mticker
    # A custom formatter prevents matplotlib from thinning the labels.
    ax.yaxis.set_major_locator(
        mticker.LogLocator(base=10, subs=[1, 2, 5], numticks=100))

    def _log_label(val, _):
        """Return a label only at the 1x, 2x and 5x positions."""
        import math
        if val <= 0:
            return ""
        exp  = math.floor(math.log10(val) + 1e-9)
        mant = round(val / 10**exp, 6)
        if   abs(mant - 1) < 0.05:
            return f"$10^{{{exp}}}$"
        elif abs(mant - 2) < 0.1:
            return f"$2 \\times 10^{{{exp}}}$"
        elif abs(mant - 5) < 0.2:
            return f"$5 \\times 10^{{{exp}}}$"
        return ""

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_log_label))
    ax.yaxis.set_minor_locator(
        mticker.LogLocator(base=10, subs=[3,4,6,7,8,9], numticks=100))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis="y", which="major", length=5, width=0.8)
    ax.tick_params(axis="y", which="minor", length=3, width=0.5)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6,
            color="gray", alpha=0.45)

    # Legend above the axes so it does not overlap the curves
    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        edgecolor="gray",
        fontsize=9,
        handlelength=1.8,
        columnspacing=1.0,
        handletextpad=0.5,
        borderaxespad=0.0,
    )

    # Hide the top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Leave room at the top for the legend
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    _save_with_bbox(fig, save_dir, "convergence_sweep.pdf")
    plt.show()


# Single-solver version (used when a solver script is run on its own)
def save_sweep_figure(sweep_data: dict, solver: str, save_dir: str,
                      N_fixed: int = None) -> None:
    """Save the M-sweep convergence plot of a single solver."""
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    styles = {
        "case1": dict(marker="o", linestyle="-",  color="#1f77b4",
                      label="Case 1 (specular)"),
        "case2": dict(marker="s", linestyle="--", color="#d62728",
                      label="Case 2 (periodic-slit)"),
    }
    plotted = False
    for label, results in sweep_data.items():
        mfs = [r.M_freq for r in results if r.eps_L2 is not None]
        eps = [r.eps_L2 for r in results if r.eps_L2 is not None]
        if mfs:
            ax.semilogy(mfs, eps, markersize=7, **styles.get(label, {}))
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    n_str = f"  ($N_b = {N_fixed}$ fixed)" if N_fixed is not None else ""
    ax.set_xlabel("Number of wavenumber bins $M$", labelpad=5)
    ax.set_ylabel("Relative $L^2$ error\n$\\varepsilon_{L^2}$", labelpad=5)
    ax.legend(framealpha=0.9)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.set_title(f"Convergence: {solver}{n_str}", pad=8)
    plt.tight_layout()
    _save(fig, save_dir, f"{solver.lower()}_sweep_convergence.pdf")
    plt.show()


# =============================================================================
# Utilities
# =============================================================================
def _save(fig, save_dir: str, fname: str) -> None:
    """Save the figure as PDF; if fname ends with .pdf an EPS copy is also written."""
    if cfg.SAVE_FIGURES:
        os.makedirs(save_dir, exist_ok=True)
        fpath = os.path.join(save_dir, fname)
        fig.savefig(fpath)
        print(f"  [fig] saved → {fpath}")
        # EPS copy for direct inclusion in LaTeX
        if fname.endswith(".pdf"):
            eps_path = fpath.replace(".pdf", ".eps")
            fig.savefig(eps_path, format="eps")
            print(f"  [fig] saved → {eps_path}")


def _save_with_bbox(fig, save_dir: str, fname: str) -> None:
    """Save with bbox_inches='tight' so a legend outside the axes is not clipped. Writes PDF and EPS."""
    if cfg.SAVE_FIGURES:
        os.makedirs(save_dir, exist_ok=True)
        fpath = os.path.join(save_dir, fname)
        fig.savefig(fpath, bbox_inches="tight")
        print(f"  [fig] saved → {fpath}")
        if fname.endswith(".pdf"):
            eps_path = fpath.replace(".pdf", ".eps")
            fig.savefig(eps_path, format="eps", bbox_inches="tight")
            print(f"  [fig] saved → {eps_path}")
