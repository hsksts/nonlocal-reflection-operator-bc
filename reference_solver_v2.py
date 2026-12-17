"""
reference_solver_v2.py
======================
Compute and save the mode-matching reference fields used to validate the
BEM/FEM solvers.

Run:  python reference_solver_v2.py   (parameters are read from sim_config.py)

Output files
  ref_case1.npy : Case 1 (rigid plane) reference field,      shape=(Ny, Nx) complex128
  ref_case2.npy : Case 2 (slit scattering) reference field,  shape=(Ny, Nx) complex128

Algorithm
  Case 1 : image method (exact solution for a rigid plane)
  Case 2 : mode matching for the infinite periodic surface (CASE2_REFERENCE = "infinite")
    1. plane-wave (angular-spectrum) expansion of the line-source field,
       including the evanescent part of the spectrum
    2. reflection coefficients R_n(kx') from mode matching for each incident
       tangential wavenumber kx'
    3. reflected field p_ref = sum over kx' and Floquet orders n of
       R_n(kx') exp(i(kxn x + kyn y)), propagating and evanescent orders
    4. total field p_total = p_inc + p_ref

  The submitted version of the paper (tag v1.0-jasa-submission) used a
  spatially windowed variant: the incident boundary pressure was restricted
  to the reflector aperture before the mode-matching response was applied,
  and only propagating components were kept.  It is retained as
  CASE2_REFERENCE = "windowed" (function compute_field_slit); the revised
  paper uses it only in Sec. IV E to separate the edge contribution.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hankel1
import sim_config as cfg

# Shared with cr_builder_v2.py
from mode_matching_utils import ky_complex as _ky_complex, mode_matching as _mode_matching


# =============================================================================
# User settings
# =============================================================================

CASES_TO_SOLVE = [1, 2]

# Reference used for Case 2: "infinite" (revised paper, Figs. 5 and 6) or
# "windowed" (submitted version; see the module docstring)
CASE2_REFERENCE = "infinite"

N_THETA    = 6000   # "infinite": Gauss-Legendre points over the incidence angle
S_MAX      = 1.2    # "infinite": evanescent incident spectrum up to |kx'| = k cosh(S_MAX)

N_KX_SYNTH = 500    # "windowed": number of kx samples for the angular-spectrum synthesis
N_X_BND    = 801    # "windowed": number of integration points on the boundary

# Must match the values in cr_builder_v2.py
T_SLIT  = 0.20
A_SLIT  = 0.50
M_ORDER = 8
N_ORDER = 8


# =============================================================================
# Case 1: rigid plane (image method)
# =============================================================================

def compute_field_rigid(X_obs: np.ndarray, Y_obs: np.ndarray,
                        x_src: float, y_src: float,
                        k: float, y_bc: float) -> np.ndarray:
    """
    Total field above the rigid plane y = y_bc (exact image-method solution).
    """
    def _h0(r: np.ndarray) -> np.ndarray:
        return (1j / 4.0) * hankel1(0, k * r)

    r_dir = np.sqrt((X_obs - x_src)**2 + (Y_obs - y_src)**2)
    p_inc = _h0(r_dir)

    y_img = 2.0 * y_bc - y_src
    r_img = np.sqrt((X_obs - x_src)**2 + (Y_obs - y_img)**2)
    p_ref = _h0(r_img)

    return p_inc + p_ref


# =============================================================================
# Case 2: slit boundary, infinite periodic surface (mode matching)
# =============================================================================

def compute_field_slit_infinite(X_obs: np.ndarray, Y_obs: np.ndarray,
                                x_src: float, y_src: float,
                                k: float, y_bc: float,
                                T: float, a: float, M: int, N: int,
                                n_theta: int = 6000, s_max: float = 1.2
                                ) -> np.ndarray:
    """
    Total field of a line source above the infinitely extended periodic slit
    surface y = y_bc.

    The line-source field is expanded in plane waves,
        (i/4) H0^(1)(k r) = (i/(4 pi)) int exp(i kx' (x - x_src) + i ky' |y - y_src|) / ky' dkx',
    with ky' = sqrt(k^2 - kx'^2) on the decaying branch for |kx'| > k.
    The propagating part is integrated over the incidence angle theta
    (kx' = k sin(theta), Gauss-Legendre) and the evanescent part over s
    (kx' = +-k cosh(s), 0 < s < s_max).  Each plane wave is reflected into the
    Floquet orders kxn = kx' + 2 pi n / T with the mode-matching coefficients
    R_n(kx'); the admittance of the open part is continued analytically to
    evanescent incidence (gamma2 = ky'/k).  All reflected orders, propagating
    and evanescent, are summed.
    """
    y_src_eff = y_src - y_bc
    x_1d      = X_obs[0, :]
    y_1d_eff  = Y_obs[:, 0] - y_bc

    # Quadrature nodes (kx') and weights; the factor 1/ky' of the expansion is
    # absorbed by the substitutions kx' = k sin(theta) and kx' = +-k cosh(s).
    xi, w = np.polynomial.legendre.leggauss(n_theta)
    kx_nodes = list(k * np.sin(0.5 * np.pi * xi * (1 - 1e-12)))
    weights  = list(0.5 * np.pi * w + 0j)
    xe, we = np.polynomial.legendre.leggauss(n_theta // 4)
    s = 0.5 * s_max * (xe + 1) + 1e-9
    for sign in (1.0, -1.0):
        kx_nodes += list(sign * k * np.cosh(s))
        weights  += list(-1j * 0.5 * s_max * we)

    p_ref = np.zeros((len(y_1d_eff), len(x_1d)), dtype=complex)
    for kx0, wq in zip(kx_nodes, weights):
        ky0    = complex(_ky_complex(kx0, k))
        R, kxn = _mode_matching(kx0, k, T, a, M, N, 0.0, ky0 / k)
        kxn    = np.real(kxn)
        kyn    = np.array([_ky_complex(v, k) for v in kxn])
        amp    = (1j / (4 * np.pi)) * wq * np.exp(1j * ky0 * y_src_eff - 1j * kx0 * x_src) * R
        p_ref += (np.exp(1j * np.outer(y_1d_eff, kyn)) * amp[None, :]) @ np.exp(1j * np.outer(kxn, x_1d))

    r_dir = np.sqrt((X_obs - x_src)**2 + (Y_obs - y_src)**2)
    return (1j / 4.0) * hankel1(0, k * r_dir) + p_ref


# =============================================================================
# Case 2: slit boundary, windowed variant of the submitted version
# (angular-spectrum synthesis of the boundary pressure on the aperture)
# =============================================================================

def _angular_spectrum(p_bnd: np.ndarray, x_bnd: np.ndarray,
                      kx_synth: np.ndarray) -> np.ndarray:
    """Angular spectrum A(kx') of the boundary pressure p_bnd."""
    dx    = x_bnd[1] - x_bnd[0]
    Phase = np.exp(-1j * np.outer(kx_synth, x_bnd))
    return (dx / np.sqrt(2*np.pi)) * (Phase @ p_bnd)


def _synthesize_reflected(R_all: np.ndarray, kxn_all: np.ndarray,
                           A_kx: np.ndarray, kx_synth: np.ndarray,
                           k: float, x_1d: np.ndarray, y_1d_eff: np.ndarray
                           ) -> np.ndarray:
    """Reflected field by angular-spectrum synthesis (vectorized)."""
    N_kx   = len(kx_synth)
    N_diff = R_all.shape[1]
    delta  = kx_synth[1] - kx_synth[0]
    pref   = np.zeros((len(y_1d_eff), len(x_1d)), dtype=complex)

    for j in range(N_diff):
        kxn_j = kxn_all[:, j]
        kyn_j = np.array([_ky_complex(kxn_j[i], k) for i in range(N_kx)],
                         dtype=complex)

        prop  = (np.abs(np.imag(kyn_j)) < 1e-8) & (np.real(kyn_j) > 0)
        if not np.any(prop):
            continue

        coef_j = np.where(prop, R_all[:, j] * A_kx, 0.0)

        Phase_x = np.exp(1j * np.outer(np.real(kxn_j), x_1d))
        Phase_y = np.exp(1j * np.outer(kyn_j,          y_1d_eff))

        weighted_y = coef_j[:, np.newaxis] * Phase_y
        pref += (delta / np.sqrt(2*np.pi)) * (weighted_y.T @ Phase_x)

    return pref


def compute_field_slit(X_obs: np.ndarray, Y_obs: np.ndarray,
                       x_src: float, y_src: float,
                       k: float, lam: float, y_bc: float,
                       T: float, a: float, M: int, N: int,
                       N_kx_synth: int, N_x_bnd: int) -> np.ndarray:
    """
    Total field above the slit boundary by mode matching + angular-spectrum
    synthesis.

    Coordinates:
        sim_config frame: boundary at y = y_bc = -1.5 m, source at y = y_src = 0 m
        mode-matching frame (boundary at y = 0):
            y_eff     = y_obs - y_bc   (height of the observation point above the boundary)
            y_src_eff = y_src - y_bc = 1.5 m
    """
    y_src_eff = y_src - y_bc
    Y_eff     = Y_obs - y_bc

    r_dir = np.sqrt((X_obs - x_src)**2 + (Y_obs - y_src)**2)
    p_inc = (1j / 4.0) * hankel1(0, k * r_dir)

    x_bnd = np.linspace(X_obs.min(), X_obs.max(), N_x_bnd)
    r_bnd = np.sqrt((x_bnd - x_src)**2 + y_src_eff**2)
    p_bnd = (1j / 4.0) * hankel1(0, k * r_bnd)

    kx_synth = 2*np.pi * np.linspace(-1.0/lam, 1.0/lam, N_kx_synth)
    print(f"    angular spectrum (N_kx={N_kx_synth}) ...", end=" ", flush=True)
    A_kx = _angular_spectrum(p_bnd, x_bnd, kx_synth)
    print("done")

    R_all   = np.zeros((N_kx_synth, 2*N + 1), dtype=complex)
    kxn_all = np.zeros((N_kx_synth, 2*N + 1), dtype=complex)

    print(f"    mode matching ({N_kx_synth} incident angles) ...",
          end=" ", flush=True)
    for i, kx0 in enumerate(kx_synth):
        inc_deg    = float(np.degrees(np.arcsin(np.clip(kx0 / k, -1.0, 1.0))))
        gamma1     = 0.0
        gamma2     = float(np.cos(np.radians(inc_deg)))
        R, kxn     = _mode_matching(kx0, k, T, a, M, N, gamma1, gamma2)
        R_all[i, :]   = R
        kxn_all[i, :] = kxn
    print("done")

    x_1d     = X_obs[0, :]
    y_1d_eff = Y_eff[:, 0]

    print(f"    synthesizing reflected field ({2*N+1} diffraction orders x {N_kx_synth} kx points) ...",
          end=" ", flush=True)
    p_ref = _synthesize_reflected(R_all, kxn_all, A_kx, kx_synth,
                                   k, x_1d, y_1d_eff)
    print("done")

    return p_inc + p_ref


# =============================================================================
# Plotting / saving
# =============================================================================

def _plot_fields(results: dict, obs_xx: np.ndarray, obs_yy: np.ndarray,
                 save_dir: str) -> None:
    n   = len(results)
    ext = [obs_xx[0], obs_xx[-1], obs_yy[0], obs_yy[-1]]

    fig1, axes1 = plt.subplots(1, n, figsize=(5*n, 4), squeeze=False)
    titles_abs = {"case1": "Case 1: $|p|$ (rigid plane)",
                  "case2": "Case 2: $|p|$ (slit scattering)"}
    for col, (label, p) in enumerate(results.items()):
        ax   = axes1[0, col]
        vmax = float(np.nanpercentile(np.abs(p), 98))
        im   = ax.imshow(np.abs(p), origin="lower", extent=ext,
                         aspect="equal", cmap="Reds",
                         vmin=0, vmax=vmax, interpolation="bilinear")
        ax.set_title(titles_abs.get(label, label))
        ax.set_xlabel("$x$ [m]");  ax.set_ylabel("$y$ [m]")
        plt.colorbar(im, ax=ax, label="$|p|$")
    plt.suptitle(f"Reference field (f = {cfg.FREQ:.0f} Hz)", y=1.01)
    plt.tight_layout()
    if cfg.SAVE_FIGURES:
        os.makedirs(save_dir, exist_ok=True)
        fp = os.path.join(save_dir, "reference_abs.pdf")
        fig1.savefig(fp, bbox_inches="tight");  print(f"  [fig] saved -> {fp}")
    plt.show()

    fig2, axes2 = plt.subplots(1, n, figsize=(5*n, 4), squeeze=False)
    titles_re = {"case1": "Case 1: Re($p$)", "case2": "Case 2: Re($p$)"}
    for col, (label, p) in enumerate(results.items()):
        ax   = axes2[0, col]
        vmax = float(np.nanpercentile(np.abs(np.real(p)), 98))
        im   = ax.imshow(np.real(p), origin="lower", extent=ext,
                         aspect="equal", cmap="bwr",
                         vmin=-vmax, vmax=vmax, interpolation="bilinear")
        ax.set_title(titles_re.get(label, label))
        ax.set_xlabel("$x$ [m]");  ax.set_ylabel("$y$ [m]")
        plt.colorbar(im, ax=ax, label="Re($p$)")
    plt.tight_layout()
    if cfg.SAVE_FIGURES:
        fp = os.path.join(save_dir, "reference_real.pdf")
        fig2.savefig(fp, bbox_inches="tight");  print(f"  [fig] saved -> {fp}")
    plt.show()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":

    k        = cfg.K
    lam      = cfg.LAM
    obs_xx   = cfg.OBS_X
    obs_yy   = cfg.OBS_Y
    x_src    = float(cfg.SOURCE_POS[0])
    y_src    = float(cfg.SOURCE_POS[1])
    y_bc     = cfg.Y_BC
    save_dir = cfg.OUTPUT_DIR

    XX, YY = np.meshgrid(obs_xx, obs_yy)
    results = {}

    if 1 in CASES_TO_SOLVE:
        print("[Case 1] rigid plane (image method) ...", end=" ", flush=True)
        p1 = compute_field_rigid(XX, YY, x_src, y_src, k, y_bc)
        results["case1"] = p1
        np.save("ref_case1.npy", p1)
        print("done  ->  ref_case1.npy")

    if 2 in CASES_TO_SOLVE:
        print(f"[Case 2] slit scattering (mode matching, {CASE2_REFERENCE} reference)")
        print(f"         T={T_SLIT} m, a={A_SLIT}, M={M_ORDER}, N={N_ORDER}")
        if CASE2_REFERENCE == "infinite":
            print(f"         N_theta={N_THETA}, s_max={S_MAX}")
            p2 = compute_field_slit_infinite(
                XX, YY, x_src, y_src, k, y_bc,
                T=T_SLIT, a=A_SLIT, M=M_ORDER, N=N_ORDER,
                n_theta=N_THETA, s_max=S_MAX,
            )
        elif CASE2_REFERENCE == "windowed":
            print(f"         N_kx_synth={N_KX_SYNTH}, N_x_bnd={N_X_BND}")
            p2 = compute_field_slit(
                XX, YY, x_src, y_src, k, lam, y_bc,
                T=T_SLIT, a=A_SLIT, M=M_ORDER, N=N_ORDER,
                N_kx_synth=N_KX_SYNTH, N_x_bnd=N_X_BND,
            )
        else:
            raise ValueError("CASE2_REFERENCE must be 'infinite' or 'windowed'")
        results["case2"] = p2
        np.save("ref_case2.npy", p2)
        print("done  ->  ref_case2.npy")

    if results:
        _plot_fields(results, obs_xx, obs_yy, save_dir)

    print("\n[ Generated files ]")
    for label, p in results.items():
        print(f"  {label}: ref_{label}.npy  shape={p.shape}  "
              f"dtype={p.dtype}  max|p|={np.nanmax(np.abs(p)):.3e}")

    print("\n[Done]")
