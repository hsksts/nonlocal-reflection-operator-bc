# -*- coding: utf-8 -*-
"""
evanescent_check.py
===================
Mode-matching utilities with a selectable evanescent branch of ky, used to
check the sign convention of the evanescent diffraction orders
(see docs/branch_fix/).

For |kx| > k the vertical wavenumber is kappa = sqrt(kx^2 - k^2) and
  legacy: ky_evan = -i*kappa  (same as the current mode_matching_utils)
  decay : ky_evan = +i*kappa  (physically decaying branch for the
                               e^{+i ky y} convention, y > 0 above the boundary)

The functions mirror mode_matching_utils / reference_solver_v2 with the
branch as an extra argument; `synthesize` can optionally include the
evanescent orders in the angular-spectrum synthesis.  This module is
imported by the branch-check scripts and has no command-line entry point.
"""
import numpy as np


def ky_branch(kx_val: complex, k: float, branch: str) -> complex:
    kx_r = np.real(kx_val)
    if k**2 > kx_r**2:
        return np.sqrt(k**2 - kx_val**2 + 0j)
    kappa = np.sqrt(kx_r**2 - k**2)
    return (-1j if branch == "legacy" else +1j) * kappa


def mode_matching_b(kx0, k, T, a, M, N, gamma1, gamma2, branch):
    """Same formulation as mode_matching_utils.mode_matching, with a selectable ky branch."""
    gamma_ave = gamma1 * a + gamma2 * (1.0 - a)
    ky0 = ky_branch(kx0, k, branch)
    kym = np.array([ky_branch(kx0 + 2*np.pi*(i - M) / T, k, branch)
                    for i in range(2*M + 1)], dtype=complex)

    Cmat = np.zeros((2*M + 1, 2*N + 1), dtype=complex)
    for i in range(2*M + 1):
        for j in range(2*N + 1):
            m = (i - M) - (j - N)
            if m == 0:
                Cmat[i, j] = 1j * (k * gamma_ave + kym[i])
            else:
                Cmat[i, j] = (-k * (gamma1 - gamma2) / (2*np.pi * m)
                              * (1.0 - np.exp(2j * np.pi * m * a)))

    R_prime = np.zeros(2*M + 1, dtype=complex)
    for i in range(2*M + 1):
        alpha = i - M
        if alpha == 0:
            R_prime[i] = -1j * (k * gamma_ave - ky0)
        else:
            R_prime[i] = (k * (gamma1 - gamma2) / (2*np.pi * alpha)
                          * (1.0 - np.exp(2j * np.pi * alpha * a)))

    R = np.linalg.lstsq(Cmat, R_prime, rcond=None)[0]
    kxn = np.array([kx0 + 2*np.pi*(i - N) / T for i in range(2*N + 1)],
                   dtype=complex)
    return R, kxn


def angular_spectrum(p_bnd, x_bnd, kx_synth):
    dx = x_bnd[1] - x_bnd[0]
    Phase = np.exp(-1j * np.outer(kx_synth, x_bnd))
    return (dx / np.sqrt(2*np.pi)) * (Phase @ p_bnd)


def synthesize(R_all, kxn_all, A_kx, kx_synth, k, x_1d, y_1d_eff,
               include_evanescent: bool, branch: str):
    N_kx = len(kx_synth)
    N_diff = R_all.shape[1]
    delta = kx_synth[1] - kx_synth[0]
    pref = np.zeros((len(y_1d_eff), len(x_1d)), dtype=complex)

    for j in range(N_diff):
        kxn_j = kxn_all[:, j]
        kyn_j = np.array([ky_branch(kxn_j[i], k, branch)
                          for i in range(N_kx)], dtype=complex)
        prop = (np.abs(np.imag(kyn_j)) < 1e-8) & (np.real(kyn_j) > 0)
        keep = prop | (np.imag(kyn_j) > 1e-8) if include_evanescent else prop
        if not np.any(keep):
            continue
        coef_j = np.where(keep, R_all[:, j] * A_kx, 0.0)
        Phase_x = np.exp(1j * np.outer(np.real(kxn_j), x_1d))
        Phase_y = np.exp(1j * np.outer(kyn_j, y_1d_eff))
        pref += (delta / np.sqrt(2*np.pi)) * ((coef_j[:, None] * Phase_y).T @ Phase_x)

    return pref
