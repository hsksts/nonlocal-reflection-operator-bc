# -*- coding: utf-8 -*-
"""
make_fig_composite_5x2_rev5.py
=========================================================================
Composite 5x2 field figures (Case 1 and Case 2): top row |p| for the
mode-matching reference and the four numerical solutions (BEM/FEM x
proposed nonlocal BC / local admittance BC), bottom row |p - p_ref| with the
relative L2 error eps of Eq. (36) printed in each panel title.

Inputs (.npy complex fields on the OBS_X x OBS_Y grid; looked up in
cfg.OUTPUT_DIR and the working directory, then in the published data/ and
data/fields/):
  ref_{case}.npy (or bem/fem_{case}_M200_pref.npy)   reference field
  bem_{case}_M200_pobs.npy, fem_{case}_M200_pobs.npy proposed BC
  bem_loc_{case}_pobs.npy,  fem_loc_{case}_pobs.npy  local BC

Outputs: results/g5_{case}_grid.eps / .pdf

The script also prints a diagnostic table per case: file provenance
(path, mtime, shape, norm), the raw eps, the eps after a global phase
alignment to the reference and the optimal phase phi, and eps against every
available reference candidate. This helps to tell apart three causes of an
unexpected eps: a phase-registration offset between solver and reference
(eps_obs ~ sqrt(eps0^2 + phi^2)), a mismatched reference file, and a stale
field file. With REGISTER_PHASE=False (default) the figure shows the raw
Eq. (36) value; REGISTER_PHASE=True aligns each field to the reference
first and is intended only for diagnosis, not for the published figures.

Run:  python make_fig_composite_5x2_rev5.py
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

import sim_config as cfg

# =============================================================================
# Settings
# =============================================================================
RESULTS_DIR = cfg.OUTPUT_DIR
M_FREQ      = 200
CASES       = ["case1", "case2"]
SAVE_FMT    = ("eps", "pdf")
LOCAL_KIND  = "normal"    # "normal" (A: gamma_open=1.0) / "tuned" (B: gamma_open=cos(theta))

DIAGNOSE       = True     # print the diagnostic table (see module docstring)
REGISTER_PHASE = False    # diagnosis only: True aligns the global phase to the
                          #   reference before computing eps / differences.
                          #   Default False = raw Eq. (36) value.

# Reference values for cross-checking; the raw eps printed in the figure
# should match these.
EXPECTED = {
    "case1": {"bem_prop": 2.58, "bem_loc": 2.58, "fem_prop": 5.99, "fem_loc": 5.98},
    "case2": {"bem_prop": 6.77, "bem_loc": 6.82, "fem_prop": 8.81, "fem_loc": 8.36},   # revised manuscript: infinite-surface reference, truncation |n| <= 8
}

P_VMAX     = 0.08
D_VMAX     = None
DIFF_SCALE = 1e3
CMAP_FIELD, CMAP_DIFF = "Reds", "Blues"

# Fixed canvas geometry (inches); the panel size follows from the total width.
FIG_W   = 7.0
ML      = 0.44
GAP     = 0.06
CB_GAP  = 0.10
CB_W    = 0.11
CB_TXT  = 0.50
MR      = 0.03
TITLE_H = 0.21
MB      = 0.40
MT      = 0.03

FS = 7
_RC = {
    "savefig.bbox":      "standard",
    "font.family":       "STIXGeneral",
    "mathtext.fontset":  "stix",
    "font.size":         FS,
    "axes.labelsize":    FS,
    "xtick.labelsize":   FS,
    "ytick.labelsize":   FS,
    "axes.titlesize":    FS,
}
plt.rcParams.update(_RC)

HEADS = [("ref",      "(a) Reference (MM)"),
         ("bem_prop", "(b) BEM, proposed"),
         ("bem_loc",  "(c) BEM, local"),
         ("fem_prop", "(d) FEM, proposed"),
         ("fem_loc",  "(e) FEM, local")]
DIFF_TTLS = {"bem_prop": "(f) BEM, proposed",
             "bem_loc":  "(g) BEM, local",
             "fem_prop": "(h) FEM, proposed",
             "fem_loc":  "(i) FEM, local"}


# =============================================================================
# File lookup (several naming candidates are tried in order; if none exists,
# all candidates are listed and the script stops)
# =============================================================================
_HERE = os.path.dirname(os.path.abspath(__file__))
_PUBLISHED_DIRS = [os.path.join(_HERE, "data", "fields"), os.path.join(_HERE, "data")]


def _cands(rel_names):
    # Order: freshly computed files (results/, working directory) first, then
    # the published files under data/, so that the figures can be drawn from a
    # fresh clone without running the solvers.
    out = []
    for name in rel_names:
        out.append(os.path.join(RESULTS_DIR, name))
        out.append(name)
    for name in rel_names:
        for d in _PUBLISHED_DIRS:
            out.append(os.path.join(d, name))
    return out


def _ref_names(case):
    return [f"ref_{case}.npy",
            f"bem_{case}_M{M_FREQ:03d}_pref.npy",
            f"fem_{case}_M{M_FREQ:03d}_pref.npy"]


def _field_names(kind, case):
    loc_tag = "loc_tuned" if LOCAL_KIND == "tuned" else "loc"
    table = {
        "ref":      _ref_names(case),
        "bem_prop": [f"bem_{case}_M{M_FREQ:03d}_pobs.npy"],
        "fem_prop": [f"fem_{case}_M{M_FREQ:03d}_pobs.npy"],
        "bem_loc":  [f"bem_{loc_tag}_{case}_pobs.npy"],
        "fem_loc":  [f"fem_{loc_tag}_{case}_pobs.npy"],
    }
    return table[kind]


def _find_field(kind, case):
    cands = _cands(_field_names(kind, case))
    for p in cands:
        if os.path.exists(p):
            if os.path.abspath(p).startswith(os.path.join(_HERE, "data") + os.sep):
                print(f"  [info] {case} {kind}: using the published file {os.path.relpath(p, _HERE)}")
            return p
    raise FileNotFoundError(
        f"[{case}] field '{kind}' not found. Candidates tried:\n  "
        + "\n  ".join(cands)
        + "\n  -> run the corresponding solver first:\n"
        + "    proposed: bem/fem_solver_v2_single_fixed.py\n"
        + "    local(A): bem/fem_solver_local_v3.py")


def _existing_refs(case):
    """Return the list of existing reference-file candidates (diagnostics)."""
    found = []
    for p in _cands(_ref_names(case)):
        if os.path.exists(p) and p not in found:
            found.append(p)
    return found


def _file_info(path):
    st = os.stat(path)
    mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))
    return mtime, st.st_size


def _load(kind, case, verbose=True):
    p = _find_field(kind, case)
    a = np.load(p).astype(np.complex128)
    if verbose:
        mtime, size = _file_info(p)
        print(f"    [{case}] {kind:9s} <- {os.path.basename(p):32s} "
              f"shape={a.shape} mtime={mtime} ||.||={np.linalg.norm(a.ravel()):.4g}")
    return a, p


def _load_raw(path):
    return np.load(path).astype(np.complex128)


# =============================================================================
# Relative L2 error and its phase diagnostics
# =============================================================================
def _optimal_phase(p, ref, mask):
    """Global phase phi (rad) minimizing || p e^{i phi} - ref ||:
    phi* = angle( sum(conj(p) * ref) )."""
    ip = np.vdot(p[mask], ref[mask])      # = sum(conj(p) * ref)
    return float(np.angle(ip))


def _rel_l2(p, ref, register=False):
    """Relative L2 error. With register=True the global phase is aligned to
    ref before evaluation. Returns (eps, phi_deg); phi_deg=0 if register=False."""
    p = np.asarray(p).ravel()
    r = np.asarray(ref).ravel()
    mask = ~np.isnan(p) & ~np.isnan(r)
    phi = 0.0
    if register:
        phi = _optimal_phase(p, r, mask)
        p = p * np.exp(1j * phi)
    num = np.linalg.norm((p - r)[mask])
    den = np.linalg.norm(r[mask])
    return float(num / den), float(np.degrees(phi))


# =============================================================================
# Diagnostic table
# =============================================================================
def diagnose(case, P_raw, P_path, ref_loaded, ref_path):
    print("\n  " + "-" * 74)
    print(f"  [diagnostics] {case}: eps breakdown (raw / phase-aligned / optimal phase phi / all ref candidates)")
    print("  " + "-" * 74)
    exp = EXPECTED[case]
    refs = _existing_refs(case)
    print(f"    ref in use: {os.path.basename(ref_path)}  "
          f"(existing ref candidates: {[os.path.basename(x) for x in refs]})")
    hdr = f"    {'panel':9s} {'raw eps':>8} {'align eps':>8} {'phi(deg)':>7} {'expect':>7}   {'eps vs each ref candidate'}"
    print(hdr)
    for key in ("bem_prop", "bem_loc", "fem_prop", "fem_loc"):
        eps_raw, _   = _rel_l2(P_raw[key], ref_loaded, register=False)
        eps_reg, phi = _rel_l2(P_raw[key], ref_loaded, register=True)
        per_ref = []
        for rp in refs:
            e, _ = _rel_l2(P_raw[key], _load_raw(rp), register=False)
            per_ref.append(f"{os.path.basename(rp)}={e*100:.2f}%")
        flag = "" if abs(eps_raw*100 - exp[key]) < 0.15 else "  <-- raw eps differs from expected"
        print(f"    {key:9s} {eps_raw*100:7.2f}% {eps_reg*100:7.2f}% "
              f"{phi:7.2f} {exp[key]:6.2f}%   " + " | ".join(per_ref) + flag)
    print("  " + "-" * 74)
    print("    How to read:")
    print("      - aligned eps == expect and phi of a few degrees -> phase-registration offset")
    print("        (re-run the proposed solver so the saved field shares the reference phase origin)")
    print("      - eps matches expect for another ref candidate  -> wrong reference file (candidate order)")
    print("      - mtime older than the other files              -> stale field (re-run that solver)")
    print("  " + "-" * 74 + "\n")


# =============================================================================
# Composite figure
# =============================================================================
def build_composite(case, ref, P, eps, ext, src_pos, y_bc):
    plt.rcParams.update(_RC)
    r  = (ext[3] - ext[2]) / (ext[1] - ext[0])
    pw = (FIG_W - ML - (CB_GAP + CB_W + CB_TXT) - 4*GAP - MR) / 5
    ph = pw * r
    fig_h = MT + TITLE_H + ph + TITLE_H + ph + MB
    print(f"  [{case}] panel {pw:.3f}x{ph:.3f} in, figure {FIG_W}x{fig_h:.2f} in")

    fig = plt.figure(figsize=(FIG_W, fig_h))

    def ax_at(row, col):
        x = ML + col * (pw + GAP)
        y = MB + (ph + TITLE_H) if row == 0 else MB
        return fig.add_axes([x/FIG_W, y/fig_h, pw/FIG_W, ph/fig_h])

    def decorate(ax, show_x, show_y):
        ax.axhline(y_bc, color="0.55", lw=0.6, ls="--")
        ax.plot(src_pos[0], src_pos[1], "k*", ms=4, zorder=5)
        ax.set_xticks([-2, 0, 2]); ax.set_yticks([-1, 0, 1])
        ax.tick_params(length=2, labelsize=FS,
                       labelbottom=show_x, labelleft=show_y)
        if show_x: ax.set_xlabel("$x$ (m)", labelpad=1, fontsize=FS)
        if show_y: ax.set_ylabel("$y$ (m)", labelpad=1, fontsize=FS)

    # Common colour scale of the difference row: 99th percentile of the
    # BEM-local difference unless D_VMAX is given explicitly.
    d_vmax = (D_VMAX if D_VMAX is not None
              else float(np.percentile(np.abs(P["bem_loc"] - ref), 99)))

    for c, (key, ttl) in enumerate(HEADS):
        ax = ax_at(0, c)
        d  = ref if key == "ref" else P[key]
        im1 = ax.imshow(np.abs(d), origin="lower", extent=ext, aspect="equal",
                        cmap=CMAP_FIELD, vmin=0, vmax=P_VMAX,
                        interpolation="bilinear")
        ax.set_title(ttl, pad=3, fontsize=FS)
        decorate(ax, show_x=False, show_y=(c == 0))

    for j, key in enumerate(["bem_prop", "bem_loc", "fem_prop", "fem_loc"]):
        ax = ax_at(1, j + 1)
        im2 = ax.imshow(np.abs(P[key] - ref) * DIFF_SCALE, origin="lower",
                        extent=ext, aspect="equal", cmap=CMAP_DIFF,
                        vmin=0, vmax=d_vmax * DIFF_SCALE,
                        interpolation="bilinear")
        ax.set_title(rf"{DIFF_TTLS[key]}, $\varepsilon={eps[key]*100:.1f}\%$",
                     pad=3, fontsize=FS)
        decorate(ax, show_x=True, show_y=(j == 0))

    fig.text((ML + pw/2)/FIG_W, (MB + ph/2)/fig_h,
             "$|p-p_{\\mathrm{ref}}|$\n(difference)",
             ha="center", va="center", fontsize=FS)

    cbx = ML + 5*pw + 4*GAP + CB_GAP
    for row, (im, lab) in enumerate(
            [(im1, "$|p|$"),
             (im2, r"$|p-p_{\mathrm{ref}}|\ (\times 10^{-3})$")]):
        y = MB + (ph + TITLE_H) if row == 0 else MB
        cax = fig.add_axes([cbx/FIG_W, y/fig_h, CB_W/FIG_W, ph/fig_h])
        cb  = fig.colorbar(im, cax=cax)
        cb.set_label(lab, fontsize=FS)
        cb.locator = ticker.MaxNLocator(nbins=5); cb.update_ticks()
        cb.ax.tick_params(labelsize=FS, length=2)

    # Check that neighbouring panel titles do not overlap.
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    for row_axes in (fig.axes[:5], fig.axes[5:9]):
        exts = []
        for a in row_axes:
            t = a.title
            if t.get_text():
                bb = t.get_window_extent(ren)
                exts.append((bb.x0/fig.dpi, bb.x1/fig.dpi, t.get_text()))
        exts.sort()
        for (x0a, x1a, ta), (x0b, x1b, tb_) in zip(exts, exts[1:]):
            if x1a > x0b + 0.005:
                print(f"    [warning] panel-title overlap: '{ta}' x '{tb_}'")

    # Check that nothing extends beyond the fixed canvas.
    tb = fig.get_tightbbox(ren)
    ov = [max(0.0, -tb.x0), max(0.0, -tb.y0),
          max(0.0, tb.x1 - FIG_W), max(0.0, tb.y1 - fig_h)]
    if max(ov) > 0.005:
        print(f"    [warning] content outside canvas {['%.3f' % v for v in ov]}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    for fmt in SAVE_FMT:
        fig.savefig(os.path.join(RESULTS_DIR, f"g5_{case}_grid.{fmt}"))
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================
def main():
    ext = [cfg.OBS_X[0], cfg.OBS_X[-1], cfg.OBS_Y[0], cfg.OBS_Y[-1]]
    all_eps = {}
    print(f"[make_fig_composite rev.5]  local kind={LOCAL_KIND}  "
          f"REGISTER_PHASE={REGISTER_PHASE}\n")

    for case in CASES:
        ref, ref_path = _load("ref", case)
        P_raw, P_path = {}, {}
        for k in ("bem_prop", "bem_loc", "fem_prop", "fem_loc"):
            P_raw[k], P_path[k] = _load(k, case)

        # Shape check (detects grid mismatches immediately)
        for k, v in P_raw.items():
            if v.shape != ref.shape:
                print(f"    [warning] {case} {k}: shape {v.shape} differs from ref {ref.shape}"
                      f" -> possible grid mismatch")

        if DIAGNOSE:
            diagnose(case, P_raw, P_path, ref, ref_path)

        # eps and fields used in the figure (default: raw value, Eq. (36))
        if REGISTER_PHASE:
            P_use, eps = {}, {}
            for k, v in P_raw.items():
                _, phi_deg = _rel_l2(v, ref, register=True)
                v_reg = v * np.exp(1j * np.radians(phi_deg))
                P_use[k] = v_reg
                eps[k], _ = _rel_l2(v_reg, ref, register=False)
        else:
            P_use = P_raw
            eps = {k: _rel_l2(v, ref, register=False)[0] for k, v in P_raw.items()}

        all_eps[case] = eps
        build_composite(case, ref, P_use, eps, ext, cfg.SOURCE_POS, cfg.Y_BC)

    # Summary of eps values (for the figure captions)
    print("\n" + "=" * 62)
    print(f" eps summary (figure captions)  REGISTER_PHASE={REGISTER_PHASE}")
    print("=" * 62)
    print(f"  {'':10s} {'BEM prop':>9} {'BEM loc':>9} "
          f"{'FEM prop':>9} {'FEM loc':>9}")
    for case in CASES:
        e = all_eps[case]
        print(f"  {case:10s} "
              f"{e['bem_prop']*100:>8.2f}% {e['bem_loc']*100:>8.2f}% "
              f"{e['fem_prop']*100:>8.2f}% {e['fem_loc']*100:>8.2f}%")
    print("=" * 62)
    print("  Expected (angle-tuned reference values):")
    for case in CASES:
        x = EXPECTED[case]
        print(f"  {case:10s} {x['bem_prop']:>8.2f}% {x['bem_loc']:>8.2f}% "
              f"{x['fem_prop']:>8.2f}% {x['fem_loc']:>8.2f}%")
    print("=" * 62)
    print("  -> If the raw eps matches the expected values the EPS files are ready; otherwise see the diagnostics above.")


if __name__ == "__main__":
    main()
