"""
cr_builder_v2.py
================
Build the wavenumber-domain reflection coefficient matrix Cr by mode
matching, and save it for the BEM/FEM solvers.

Run:  python cr_builder_v2.py   (parameters are read from sim_config.py)

Output files
  Case 1 -> Cr_case1_M{m_freq:03d}.npy   (e.g. Cr_case1_M080.npy)
  Case 2 -> Cr_case2_M{m_freq:03d}.npy   (e.g. Cr_case2_M080.npy)

Matrix definition
  Cr[row, col] = Cr[kx_out grid index, kx_in grid index]
  -> phat_r = Cr @ phat_i   (incident spectrum -> reflected spectrum)
  -> loaded directly by bem_solver_v2.py / fem_solver_v2.py

Correspondence with the paper
  Mode-matching analysis of Section IV.A; the resulting Cr is the
  reflection coefficient matrix shown in Fig. 3.
"""

import os
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import sim_config as cfg

# Shared with reference_solver_v2.py
from mode_matching_utils import ky_complex as _ky_complex, mode_matching as _mode_matching


# =============================================================================
# User settings
# =============================================================================

# Cases to build (1=specular, 2=periodic-slit, [1,2]=both)
CASES_TO_BUILD = [1, 2]

# ── Slit boundary parameters (Case 2) ─────────────────────────────────────────
T_SLIT  = 0.20   # Slit period [m]  (T/lambda approx 0.87 at 1500 Hz)
A_SLIT  = 0.50   # Opening ratio: slit width / period = 0.10 m / 0.20 m
M_ORDER = 8      # Mode-matching truncation order M (diffraction orders -M to +M)
N_ORDER = 8      # Reflected order truncation N (typically N = M)
# |n| <= 8 is used in all computations of the paper (it includes every propagating
# order up to 3000 Hz and the evanescent orders needed for the extended support).
# The submitted version (tag v1.0-jasa-submission) used 2; at 1500 Hz the errors
# change by less than 0.1 percentage point.


# =============================================================================
# Construction of the Cr matrix
# =============================================================================

def build_Cr_case1(Nbin: int) -> np.ndarray:
    """
    Analytic Cr matrix for Case 1 (rigid plane).

    A rigid plane has reflection coefficient R = +1 at all frequencies and
    angles of incidence; there is no scattering (diffraction), so Cr is the
    identity matrix.
    """
    return np.eye(Nbin, dtype=complex)


def build_Cr_case2(k: float, lam: float, Nbin: int,
                   T: float, a: float, M: int, N: int) -> np.ndarray:
    """
    Cr matrix for Case 2 (periodic-slit boundary) by mode matching.

    Admittance settings:
        - closed part (x mod T <  a*T): gamma1 = 0 (rigid)
        - open part   (x mod T >= a*T): gamma2 = cos(theta_inc)
          (characteristic admittance)

    Parameters
    ----------
    k, lam  : wavenumber and wavelength
    Nbin    : number of kx grid points
    T, a    : period and opening ratio
    M, N    : mode-matching truncation orders

    Returns
    -------
    Cr : shape (Nbin, Nbin) complex
         Cr[kx_out_idx, kx_in_idx]
    """
    kx_grid = 2*np.pi * np.linspace(-1.0/lam, 1.0/lam, Nbin)

    R_all   = np.zeros((Nbin, 2*N + 1), dtype=complex)
    kxn_all = np.zeros((Nbin, 2*N + 1), dtype=complex)

    for i, kx0 in enumerate(kx_grid):
        inc_deg      = float(np.degrees(np.arcsin(np.clip(kx0 / k, -1.0, 1.0))))
        gamma1       = 0.0
        gamma2       = float(np.cos(np.radians(inc_deg)))

        R, kxn          = _mode_matching(kx0, k, T, a, M, N, gamma1, gamma2)
        R_all[i, :]     = R
        kxn_all[i, :]   = kxn

    Cr = np.zeros((Nbin, Nbin), dtype=complex)

    for i in range(Nbin):
        for j in range(2*N + 1):
            kx_out = kxn_all[i, j]

            if np.abs(np.imag(kx_out)) > 1e-8:
                continue
            kx_out_r = float(np.real(kx_out))

            if np.abs(kx_out_r) > k * (1.0 + 1e-6):
                continue

            row = int(np.argmin(np.abs(kx_grid - kx_out_r)))
            col = i

            if np.abs(R_all[i, j]) > np.abs(Cr[row, col]):
                Cr[row, col] = R_all[i, j]

    return Cr


# =============================================================================
# Plotting
# =============================================================================

def _setup_pub_style():
    plt.rcParams.update({
        "font.family"     : "serif",
        "font.size"       : 12,
        "axes.labelsize"  : 13,
        "axes.titlesize"  : 12,
        "xtick.labelsize" : 11,
        "ytick.labelsize" : 11,
        "legend.fontsize" : 11,
        "figure.dpi"      : 200,
        "savefig.dpi"     : 300,
        "savefig.bbox"    : "tight",
        "text.usetex"     : False,
    })


def _plot_cr_matrices(Cr_dict: dict, kx_grid: np.ndarray,
                      save_dir: str) -> None:
    _setup_pub_style()

    subtitles = {
        "case1": "(a) Case 1: Specular reflector (rigid plane)",
        "case2": "(b) Case 2: Scattering reflector (periodic slit)",
    }
    M       = next(iter(Cr_dict.values())).shape[0]
    k_range = [kx_grid[0], kx_grid[-1]]
    ext = [k_range[0], k_range[1], k_range[1], k_range[0]]

    for label, Cr in Cr_dict.items():
        fig, ax = plt.subplots(figsize=(4.8, 4.6))

        im = ax.imshow(np.abs(Cr), extent=ext, aspect="equal",
                       cmap="Reds", vmin=0, vmax=1.0, origin="upper",
                       interpolation="nearest")

        cb = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
        cb.set_label("$|C_r|$", fontsize=12)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])

        for kval in [cfg.K, -cfg.K]:
            ax.axhline(y=kval, color="gray", lw=0.8, linestyle="--", alpha=0.7)
            ax.axvline(x=kval, color="gray", lw=0.8, linestyle="--", alpha=0.7)

        ax.set_xlabel("Incident wavenumber\n$k_x'$ (rad/m)")
        ax.set_ylabel("Reflected wavenumber\n$k_x$ (rad/m)")
        title_str = subtitles.get(label, label) + ("\n"
                    f"$f = {cfg.FREQ:.0f}$ Hz,  $M = {M}$ bins")
        ax.set_title(title_str, pad=10)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        if cfg.SAVE_FIGURES:
            os.makedirs(save_dir, exist_ok=True)
            fpath = os.path.join(save_dir, f"Cr_{label}_matrix.pdf")
            fig.savefig(fpath)
            print(f"  [fig] saved → {fpath}")
        plt.show()


def _plot_diag(Cr_dict: dict, kx_grid: np.ndarray, save_dir: str) -> None:
    _setup_pub_style()

    styles = {
        "case1": dict(color="#1f77b4", linestyle="-",
                      label="Case 1 (specular reflector)"),
        "case2": dict(color="#d62728", linestyle="--",
                      label="Case 2 (periodic-slit reflector)"),
    }

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    for label, Cr in Cr_dict.items():
        st = styles.get(label, dict(color="black", linestyle="-"))
        ax.plot(kx_grid, np.abs(np.diag(Cr)), linewidth=1.5, **st)

    for kval in [cfg.K, -cfg.K]:
        ax.axvline(kval, color="gray", lw=0.9, linestyle=":", alpha=0.7,
                   label="_nolegend_")
    ax.axhline(1.0, color="lightgray", lw=0.7, linestyle="-",
               label="_nolegend_")

    ax.set_xlim(kx_grid[0], kx_grid[-1])
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("Wavenumber $k_x = k_x'$ (rad/m)", labelpad=6)
    ax.set_ylabel("$|C_r(k_x', k_x)|$  at  $k_x' = k_x$", labelpad=6)
    M_diag = next(iter(Cr_dict.values())).shape[0]
    title_diag = (f"Diagonal elements  $|C_r(k_x', k_x)|_{{k_x'=k_x}}$"
                  f"    ($f = {cfg.FREQ:.0f}$ Hz,  $M = {M_diag}$)")
    ax.set_title(title_diag, pad=8)
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    if cfg.SAVE_FIGURES:
        os.makedirs(save_dir, exist_ok=True)
        fpath = os.path.join(save_dir, "Cr_diagonal.pdf")
        fig.savefig(fpath)
        print(f"  [fig] saved → {fpath}")
    plt.show()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":

    k        = cfg.K
    lam      = cfg.LAM
    save_dir = cfg.OUTPUT_DIR

    mfreq_targets = sorted(set(
        ([cfg.M_FREQ_REF] if cfg.M_FREQ_REF not in cfg.MFREQ_LIST else [])
        + cfg.MFREQ_LIST
    ))

    print(f"[ M_FREQ targets ] {mfreq_targets}")
    print(f"[ Cases to build  ] {CASES_TO_BUILD}")
    print()

    generated = []

    for m_freq in mfreq_targets:
        kx_grid = 2*np.pi * np.linspace(-1.0/lam, 1.0/lam, m_freq)

        if 1 in CASES_TO_BUILD:
            Cr1   = build_Cr_case1(m_freq)
            fpath = cfg.cr_path("case1", m_freq)
            np.save(fpath, Cr1)
            generated.append(("case1", m_freq, fpath))
            print(f"  [Case 1] M={m_freq:3d}  →  {fpath}")

        if 2 in CASES_TO_BUILD:
            print(f"  [Case 2] M={m_freq:3d}  mode-matching ...",
                  end=" ", flush=True)
            Cr2   = build_Cr_case2(k, lam, m_freq,
                                   T=T_SLIT, a=A_SLIT, M=M_ORDER, N=N_ORDER)
            fpath = cfg.cr_path("case2", m_freq)
            np.save(fpath, Cr2)
            generated.append(("case2", m_freq, fpath))
            print(f"done  →  {fpath}")

    print(f"\n[ Visualizing Cr for M_FREQ = {cfg.M_FREQ_REF} ]")
    Cr_dict_ref = {}
    kx_ref = 2*np.pi * np.linspace(-1.0/lam, 1.0/lam, cfg.M_FREQ_REF)
    for label in (["case1"] if 1 in CASES_TO_BUILD else []) + \
                 (["case2"] if 2 in CASES_TO_BUILD else []):
        p = cfg.cr_path(label, cfg.M_FREQ_REF)
        if pathlib.Path(p).exists():
            Cr_dict_ref[label] = np.load(p).astype(complex)

    if Cr_dict_ref:
        _plot_cr_matrices(Cr_dict_ref, kx_ref, save_dir)
        _plot_diag(Cr_dict_ref, kx_ref, save_dir)

    print(f"\n[ Generated files ]  total {len(generated)}")
    for label, mf, fp in generated:
        print(f"  {label}  M={mf:3d}  →  {fp}")

    print("\n[Done]  Run bem_solver_v2.py / fem_solver_v2.py next.")
