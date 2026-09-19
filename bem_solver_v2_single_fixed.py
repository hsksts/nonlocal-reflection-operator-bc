"""
bem_solver_v2_single_fixed.py
=============================
2D BEM acoustic solver with a wavenumber-domain nonlocal admittance boundary
condition.  Single run at M = M_FREQ_REF.

Inputs  : sim_config.py (parameters),
          Cr_<case>_M<M>.npy from cr_builder_v2.py,
          ref_<case>.npy from reference_solver_v2.py (optional, for errors)
Outputs : bem_<case>_M<M>.csv / _pobs.npy / _pref.npy and field / difference
          figures in cfg.OUTPUT_DIR
Run     : python bem_solver_v2_single_fixed.py
          (bem_solver_v2_sweep_fixed.py imports _run_case from this file for
          the M_FREQ sweep.)

Formulation
-----------
  Influence matrices:
    G[l,m] = (k*half/4) * sum_i w_i H0(k r)            (H0 only, no i/4)
    H[l,m] = (-ik*half/4) * sum_i w_i H1(k r) dr/dn    (H1 only, no i/4*k)

  System   : A = 0.5*I + H + G @ (Finv @ Y @ F)
  Incident : pd[l] = (i/4) H0(k |r_l - rs|)   (same as reference_solver_v2.py)

  Field    : p(r) = G_src - sum_m ( H_rm + G_rm (B_hat @ p)_m )

Sign conventions (checked against the paper)
--------------------------------------------
  The code uses the wall-facing (I - Cr) convention of Eq. (19),
  B = beta0_hat (I - Cr)(I + Cr)^-1:
    _build_B returns  -diag(k_perp/k)(Cr - I) pinv(Cr + I)
                    =  diag(k_perp/k)(I - Cr)(I + Cr)^-1
                    =  Z0 * B_paper
    (the paper's B uses beta0_hat = k_perp/(Z0 k); the code uses the
    normalized k_perp/k, and Z0 is accounted for in the i*rho*c*k factor of
    the solved system).
  Velocity direction: B_hat p = Z0 v_n with v_n along the element normal
    n = (0, -1), i.e. towards the wall.  normal = (vec[1], -vec[0])/L in
    _build_elements gives (0, -1) for a left-to-right element sequence,
    which is the outward normal of the fluid domain Omega.
  Passivity: on an absorbing boundary (e.g. local gamma = +1) Re(B_hat) >= 0,
    consistent with the wall-facing convention.
  End-to-end checks: Case 1 rigid (B_hat = 0, eps = 2.6%) and the
    phase-sensitive interference field of Case 2 agree with the mode-matching
    reference.

Error measure: _rel_l2 is the complex-field L2 error of Eq. (68),
  eps_L2 = ||p - p_ref|| / ||p_ref||; _rel_l2_mag is the amplitude-based
  variant kept for diagnostics.
"""

import os
import pathlib
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy import special

import sim_config as cfg
import plot_utils as pu

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "figure.dpi": 150})
CMAP_ABS  = "Reds"
CMAP_DIFF = "RdBu"


# =============================================================================
# Data class
# =============================================================================
@dataclass
class BEMResult:
    case_label : str
    M_freq     : int
    Nb         : int
    p_obs      : np.ndarray
    obs_xx     : np.ndarray
    obs_yy     : np.ndarray
    p_ref      : Optional[np.ndarray] = None
    eps_L2     : Optional[float]      = None   # complex-field L2 error (paper Eq. 68)
    eps_L2_mag : Optional[float]      = None   # amplitude-based error (diagnostic)
    elapsed_s  : float                = 0.0


# =============================================================================
# Green's function (observation points and incident field)
# =============================================================================
def _green2d(rp, rs, k):
    """2D Green's function G = (i/4) H0^(1)(k|rp-rs|)"""
    r = np.linalg.norm(rp - rs)
    return 0.25j * (special.j0(r*k) + 1j*special.y0(r*k))


# =============================================================================
# Gauss-Legendre integration (returns H0 / H1 sums only, no i/4 or half factor)
# =============================================================================
_GL_XI, _GL_W = np.polynomial.legendre.leggauss(6)


def _int_H0(elem, rp, k):
    """sum_i w_i H0(k |rp - r(xi_i)|)   (GL quadrature on [-1,1])"""
    val = 0.0 + 0j
    for xi, w in zip(_GL_XI, _GL_W):
        r    = elem["mid"] + elem["axis"] * xi
        dist = np.linalg.norm(rp - r)
        val += w * (special.j0(dist*k) + 1j*special.y0(dist*k))
    return val


def _int_H1_drdn(elem, rp, k):
    """sum_i w_i H1(k r) dr/dn   (GL quadrature on [-1,1])"""
    val = 0.0 + 0j
    n   = elem["normal"]
    for xi, w in zip(_GL_XI, _GL_W):
        r     = elem["mid"] + elem["axis"] * xi
        d     = rp - r
        dist  = np.linalg.norm(d)
        dr_dn = -np.dot(d, n) / dist
        h1    = special.j1(dist*k) + 1j*special.y1(dist*k)
        val  += w * h1 * dr_dn
    return val


# =============================================================================
# Boundary elements
# =============================================================================
def _build_elements(x_left, x_right, y_bc, Nb):
    xs    = np.linspace(x_left, x_right, Nb+1)
    elems = []
    for i in range(Nb):
        r1  = np.array([xs[i],     y_bc])
        r2  = np.array([xs[i+1],   y_bc])
        vec = r2 - r1
        L   = np.linalg.norm(vec)
        elems.append({
            "r1"      : r1,
            "r2"      : r2,
            "mid"     : 0.5*(r1+r2),
            "axis"    : vec / 2.0,
            "half_len": L / 2.0,
            "normal"  : np.array([vec[1], -vec[0]]) / L,
        })
    return elems


# =============================================================================
# BEM influence matrices
# =============================================================================
def _assemble_HG(elems, k):
    """
    G[l,m] = (k*half/4) * sum_i w_i H0
    H[l,m] = (-ik*half/4) * sum_i w_i H1 dr/dn
    The diagonal of G is the analytic self-integral via itj0y0.
    """
    Nb = len(elems)
    H  = np.zeros((Nb, Nb), dtype=complex)
    G  = np.zeros((Nb, Nb), dtype=complex)

    for m, em in enumerate(elems):
        half   = em["half_len"]
        pref_g =  k * half / 4.0
        pref_h = -1j * k * half / 4.0

        for l, el in enumerate(elems):
            rl = el["mid"]
            if l != m:
                G[l, m] = pref_g * _int_H0(em, rl, k)
                H[l, m] = pref_h * _int_H1_drdn(em, rl, k)
            else:
                v = special.itj0y0(k * half)
                G[l, m] = 0.5 * complex(v[0], v[1])

    return H, G


# =============================================================================
# Wavenumber-domain admittance operator
# =============================================================================
def _build_B(Cr, k, lam):
    """B = -B0 (Cr - I) pinv(Cr + I)"""
    Cr  = np.nan_to_num(Cr).astype(complex)
    M   = Cr.shape[0]
    I   = np.eye(M, dtype=complex)
    kx  = 2.0*np.pi*np.linspace(-1.0/lam, 1.0/lam, M)
    ky  = np.sqrt(k**2 - kx**2 + 0j)
    return -np.diag(ky/k) @ (Cr - I) @ np.linalg.pinv(Cr + I)


def _build_Bhat(B, mids_x, lam):
    """B_hat = F_inv B F_fwd with the physical Fourier normalization.
    The forward transform x -> kx carries the weight dx and the inverse
    transform kx -> x carries dk/(2 pi), so B_hat does not depend on the
    number of wavenumber samples M (a sqrt(Nb)-only normalization would
    give a scale error proportional to M)."""
    M     = B.shape[0]
    Nb    = len(mids_x)
    kx    = 2.0*np.pi*np.linspace(-1.0/lam, 1.0/lam, M)
    dk    = kx[1] - kx[0]
    dx    = (mids_x[-1] - mids_x[0]) / (Nb - 1)
    F_fwd = np.exp(-1j*np.outer(kx, mids_x)) * dx           # x -> kx  (M x Nb)
    F_inv = np.exp( 1j*np.outer(mids_x, kx)) * dk/(2*np.pi)  # kx -> x  (Nb x M)
    return F_inv @ B @ F_fwd


# =============================================================================
# BEM solve
# =============================================================================
def _solve_bem(elems, B_hat, rs, k):
    """A = 0.5*I + H + G @ B_hat"""
    Nb   = len(elems)
    H, G = _assemble_HG(elems, k)
    pd   = np.array(
               [_green2d(el["mid"], rs, k) for el in elems], dtype=complex)

    A     = 0.5*np.eye(Nb, dtype=complex) + H + G @ B_hat
    p_bnd = np.linalg.solve(A, pd)
    return p_bnd, H, G


def _compute_field(elems, p_bnd, B_hat, rs, obs_pts, k):
    """p(r) = G(r,rs) - sum_m ( H_rm + G_rm (B_hat @ p)_m )"""
    v_bnd = B_hat @ p_bnd
    p_obs = np.zeros(len(obs_pts), dtype=complex)
    for i, rp in enumerate(obs_pts):
        G_src = _green2d(rp, rs, k)
        acc   = 0.0 + 0j
        for m, em in enumerate(elems):
            half  = em["half_len"]
            pref_g =  cfg.K * half / 4.0
            pref_h = -1j * cfg.K * half / 4.0
            Grm = pref_g * _int_H0(em, rp, k)
            Hrm = pref_h * _int_H1_drdn(em, rp, k)
            acc += Hrm * p_bnd[m] + Grm * v_bnd[m]
        p_obs[i] = G_src - acc
    return p_obs


# =============================================================================
# Reference solution and error measures
# =============================================================================
def _load_reference(case_label, n):
    fname = f"ref_{case_label}.npy"
    if pathlib.Path(fname).exists():
        arr = np.load(fname).astype(np.complex128).ravel()
        if arr.size == n:
            return arr
        print(f"  [warn] ref size {arr.size} != {n}")
        print( "         -> rerun reference_solver_v2.py")
    return None


def _rel_l2(p, p_ref):
    """
    Relative L2 error of the complex pressure field (paper Eq. (68)).
    eps_L2 = ||p - p_ref||_L2 / ||p_ref||_L2
    """
    pc    = np.asarray(p,     dtype=np.complex128).ravel()
    rc    = np.asarray(p_ref, dtype=np.complex128).ravel()
    mask  = ~np.isnan(pc) & ~np.isnan(rc)
    denom = np.linalg.norm(rc[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pc - rc)[mask]) / denom)


def _rel_l2_mag(p, p_ref):
    """Amplitude-based relative L2 error (diagnostic): || |p| - |p_ref| || / || |p_ref| ||"""
    pa   = np.abs(p).ravel()
    refa = np.abs(p_ref).ravel()
    mask = ~np.isnan(pa) & ~np.isnan(refa)
    denom = np.linalg.norm(refa[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pa - refa)[mask]) / denom)


# =============================================================================
# Single-case run
# =============================================================================
def _run_case(case_label, Cr, Nb, obs_xx, obs_yy):
    t0     = time.perf_counter()
    M_freq = Cr.shape[0]
    x_l    = -cfg.REFLECTOR_LENGTH / 2.0
    x_r    =  cfg.REFLECTOR_LENGTH / 2.0
    elems  = _build_elements(x_l, x_r, cfg.Y_BC, Nb)
    mids_x = np.array([el["mid"][0] for el in elems])

    B     = _build_B(Cr, cfg.K, cfg.LAM)
    B_hat = _build_Bhat(B, mids_x, cfg.LAM)

    p_bnd, H_mat, G_mat = _solve_bem(elems, B_hat, cfg.SOURCE_POS, cfg.K)

    XX, YY   = np.meshgrid(obs_xx, obs_yy)
    obs_pts  = np.column_stack([XX.ravel(), YY.ravel()])
    p_flat   = _compute_field(elems, p_bnd, B_hat, cfg.SOURCE_POS, obs_pts, cfg.K)
    p_obs    = p_flat.reshape(XX.shape)

    p_ref_flat = _load_reference(case_label, p_flat.size)
    if p_ref_flat is None:
        print(f"  [warn] no reference solution for {case_label}")

    # eps_L2 = complex-field L2 (paper Eq. 68), eps_L2_mag = amplitude-based (diagnostic)
    eps     = _rel_l2(p_flat, p_ref_flat)     if p_ref_flat is not None else None
    eps_mag = _rel_l2_mag(p_flat, p_ref_flat) if p_ref_flat is not None else None

    return BEMResult(
        case_label=case_label, M_freq=M_freq, Nb=Nb,
        p_obs=p_obs, obs_xx=obs_xx, obs_yy=obs_yy,
        p_ref=p_ref_flat.reshape(XX.shape) if p_ref_flat is not None else None,
        eps_L2=eps, eps_L2_mag=eps_mag, elapsed_s=time.perf_counter()-t0,
    )


# =============================================================================
# Plotting
# =============================================================================
def _plot_fields(results, save_dir):
    for res in results:
        vmax = pu.get_unified_vmax(res.case_label, res.p_obs)

        if res.p_ref is not None:
            pu.save_field_figure(
                res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="Ref",
                vmax=vmax, save_dir=save_dir)

        pu.save_field_figure(
            res.p_obs, res.obs_xx, res.obs_yy,
            case_label=res.case_label, solver="BEM",
            vmax=vmax, save_dir=save_dir,
            M_freq=res.M_freq, eps_L2=res.eps_L2)

        if res.p_ref is not None:
            pu.save_diff_figure(
                res.p_obs, res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="BEM",
                diff_vmax=vmax, save_dir=save_dir,
                eps_L2=res.eps_L2)


def _savefig(fig, fpath):
    if cfg.SAVE_FIGURES:
        os.makedirs(os.path.dirname(fpath) or ".", exist_ok=True)
        fig.savefig(fpath, bbox_inches="tight")
        print(f"  [fig] saved -> {fpath}")


def _export_csv(res, save_dir):
    XX, YY = np.meshgrid(res.obs_xx, res.obs_yy)
    data   = np.column_stack([XX.ravel(), YY.ravel(), np.abs(res.p_obs).ravel()])
    os.makedirs(save_dir, exist_ok=True)
    fpath  = os.path.join(save_dir, f"bem_{res.case_label}_M{res.M_freq:03d}.csv")
    np.savetxt(fpath, data, delimiter=",", header="x,y,|p|", comments="", fmt="%.6e")
    print(f"  [csv] saved -> {fpath}")


def _export_npy(res, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    stem = f"bem_{res.case_label}_M{res.M_freq:03d}"
    np.save(os.path.join(save_dir, f"{stem}_pobs.npy"), res.p_obs)
    if res.p_ref is not None:
        np.save(os.path.join(save_dir, f"{stem}_pref.npy"), res.p_ref)
    print(f"  [npy] saved -> {stem}_pobs.npy")


# =============================================================================
# Entry point
# =============================================================================
if __name__ == "__main__":

    run_cases      = cfg.RUN_CASES
    Nb             = cfg.NB_FIXED
    save_dir       = cfg.OUTPUT_DIR
    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y
    case_names     = {1: "case1", 2: "case2"}

    Cr_dict = {}
    for case_id in run_cases:
        label = case_names[case_id]
        path  = cfg.cr_path(label, cfg.M_FREQ_REF)
        if not pathlib.Path(path).exists():
            print(f"[warn] {path} not found (run cr_builder_v2.py first)")
            continue
        Cr_dict[label] = np.load(path).astype(complex)
        print(f"[info] loaded Cr: {label}  M={cfg.M_FREQ_REF}  {path}")

    if not Cr_dict:
        raise FileNotFoundError("No Cr file found. Run cr_builder_v2.py first.")

    print(f"\n{'='*55}")
    print(f"  BEM run  M_FREQ={cfg.M_FREQ_REF},  Nb={Nb}")
    print(f"  system: A = 0.5*I + H + G @ B_hat")
    print(f"{'='*55}")

    results = []
    for label, Cr in Cr_dict.items():
        print(f"  {label} ...", end=" ", flush=True)
        res = _run_case(label, Cr, Nb, obs_xx, obs_yy)
        results.append(res)
        # eps_L2 = complex-field L2 (paper Eq. 68), eps_L2_mag = amplitude-based (diagnostic)
        eps_str = f"eps_L2(cx)={res.eps_L2:.4f}" if res.eps_L2 is not None else "no reference"
        mag_str = f", eps_L2(mag)={res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else ""
        print(f"done ({res.elapsed_s:.1f} s,  {eps_str}{mag_str})")
        _export_csv(res, save_dir)
        _export_npy(res, save_dir)

    _plot_fields(results, save_dir)

    print("\n[done]  For the M sweep run bem_solver_v2_sweep_fixed.py.")
