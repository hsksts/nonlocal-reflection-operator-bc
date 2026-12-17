"""
mode_matching_utils.py
======================
Shared mode-matching routines for a periodic admittance boundary.
Imported by cr_builder_v2.py and reference_solver_v2.py; not run directly.
"""

import numpy as np


def ky_complex(kx_val: complex, k: float) -> complex:
    """
    Return the normal wavenumber ky = sqrt(k^2 - kx^2).

    Evanescent components (|kx| > k) are taken as +i*sqrt(kx^2 - k^2), i.e. the
    physical branch that decays upward for reflected modes exp(+i ky y) with the
    time convention exp(-i omega t).  This corresponds to
    k_perp,n = i sqrt(k_Gamma,n^2 - k^2) in Sec. IV A of the paper.

    Note: the opposite branch -i*sqrt(kx^2 - k^2) (growing upward) leaves the
    synthesized reference field and Cr bounded (only propagating orders are
    summed), but it enters the diagonal terms i(k*gamma +/- kappa) of the
    mode-matching system and therefore changes the reflection coefficients of the
    propagating orders.  Comparison with independent solutions (local-admittance
    BEM/FEM) confirmed that the decaying branch is the physical one; see
    docs/branch_fix.
    """
    kx_r = np.real(kx_val)
    if k**2 > kx_r**2:
        return np.sqrt(k**2 - kx_val**2 + 0j)
    else:
        return 1j * np.sqrt(kx_r**2 - k**2)


def mode_matching(kx0: float, k: float, T: float, a: float,
                  M: int, N: int,
                  gamma1: complex, gamma2: complex):
    """
    Mode-matching solution for a periodic admittance boundary.

    Boundary condition (Robin type):
        dp/dy + i k gamma(x) p = 0  at y = 0
    with gamma(x) = gamma1 for (x mod T) < a*T and gamma2 otherwise.

    Important note on the Fourier convention:
        The Fourier coefficients in this implementation use exp(+2*pi*i*m*a)
        rather than the usual exp(-2*pi*i*m*a).  As a result the effective
        gamma(x) pattern is mirrored with respect to the naive description
        above; for a = 0.5 the actual layout is
            gamma2 (region 2) for x mod T in [0, a*T)
            gamma1 (region 1) for x mod T in [a*T, T).
        The mode-matching solver, Cr and the reference solution all share this
        convention and are self-consistent, so the code is unchanged.  Any
        other model that builds a diagonal admittance gamma(x) directly (e.g.
        the local-impedance solvers) must register it with (-x) mod T,
        otherwise it is mirrored left-right.
        (See local_gamma in make_fig_local_comparison.py.)

    Parameters
    ----------
    kx0          : tangential wavenumber of the incident plane wave [rad/m]
    k            : acoustic wavenumber [rad/m]
    T            : boundary period [m]
    a            : fill fraction (0 < a < 1)
    M, N         : truncation orders for rows and columns
    gamma1       : admittance of region 1 (x mod T < a*T)
    gamma2       : admittance of region 2 (elsewhere)

    Returns
    -------
    R    : reflection coefficient vector, shape (2N+1,) complex;
           element n corresponds to diffraction order n-N
    kxn  : tangential wavenumbers of the reflected orders, shape (2N+1,) complex
    """
    gamma_ave = gamma1 * a + gamma2 * (1.0 - a)
    ky0 = ky_complex(kx0, k)

    # Normal wavenumbers of the output modes
    kym = np.array([ky_complex(kx0 + 2*np.pi*(i - M) / T, k)
                    for i in range(2*M + 1)], dtype=complex)

    # Coefficient matrix Cmat (2M+1 x 2N+1)
    Cmat = np.zeros((2*M + 1, 2*N + 1), dtype=complex)
    for i in range(2*M + 1):
        for j in range(2*N + 1):
            m = (i - M) - (j - N)
            if m == 0:
                Cmat[i, j] = 1j * (k * gamma_ave + kym[i])
            else:
                Cmat[i, j] = (-k * (gamma1 - gamma2) / (2*np.pi * m)
                              * (1.0 - np.exp(2j * np.pi * m * a)))

    # Right-hand side vector R_prime (2M+1,)
    R_prime = np.zeros(2*M + 1, dtype=complex)
    for i in range(2*M + 1):
        alpha = i - M
        if alpha == 0:
            R_prime[i] = -1j * (k * gamma_ave - ky0)
        else:
            R_prime[i] = (k * (gamma1 - gamma2) / (2*np.pi * alpha)
                          * (1.0 - np.exp(2j * np.pi * alpha * a)))

    R   = np.linalg.lstsq(Cmat, R_prime, rcond=None)[0]
    kxn = np.array([kx0 + 2*np.pi*(i - N) / T for i in range(2*N + 1)],
                   dtype=complex)
    return R, kxn
