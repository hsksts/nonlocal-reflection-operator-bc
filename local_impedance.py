"""
local_impedance.py
==================
Local (pointwise) periodic admittance gamma(x) for the conventional
BEM/FEM baseline, used for comparison with the nonlocal Cr method.

Physical model
  Robin boundary condition
      dp/dn + i*k*gamma(x)*p = 0   on  y = y_bc
  where gamma(x) is the normalized admittance (gamma = rho*c*Y_SI, dimensionless).

  Case 1 (specular reflector): gamma(x) = 0 (rigid plane)
  Case 2 (periodic-slit reflector, mirrored convention):
      (-x) mod T <  a*T        -> gamma = gamma_closed (default 0, rigid)
      a*T <= (-x) mod T < T    -> gamma = gamma_open   (default 1, characteristic admittance)
      x is mirrored before taking the modulo so that the periodic phase
      matches the mode-matching expansion in cr_builder_v2.py.

Relation to cr_builder_v2.py
  In the mode-matching Cr the open-slit admittance is angle dependent,
  gamma_open = cos(theta_inc).  In this local model gamma_open is an
  angle-independent constant.  That is the "mesh the geometry as usual and
  prescribe a local admittance in advance" approach.

Integration accuracy
  When a BEM element or FEM boundary edge straddles a step of gamma(x),
  a simple midpoint evaluation is inaccurate.  This module therefore
  provides Gauss-Legendre quadrature for integrals of the form
  int gamma(x) N_i(x) N_j(x) dl along an edge.

Run `python local_impedance.py` for a self-test and a plot of gamma(x).
"""

import numpy as np

# Gauss-Legendre quadrature nodes/weights on [-1, 1]
_GL5_XI, _GL5_W = np.polynomial.legendre.leggauss(5)


# =============================================================================
# Evaluation of gamma(x)
# =============================================================================
def gamma_specular(x):
    """
    Case 1: rigid plane, gamma(x) = 0.

    Parameters
    ----------
    x : float or array_like
        x coordinate on the boundary [m]

    Returns
    -------
    gamma : complex ndarray
        Zeros with the same shape as x (dtype=complex)
    """
    x_arr = np.atleast_1d(x).astype(float)
    return np.zeros_like(x_arr, dtype=complex)


def gamma_periodic_slit(x, T, a,
                         gamma_closed=0.0+0.0j,
                         gamma_open=1.0+0.0j):
    """
    Case 2: local admittance gamma(x) of the periodic-slit boundary.

    Coordinate convention
      x is mirrored before taking the modulo,
          x_mod = (-x) mod T,
      so that the periodic phase matches the mode-matching expansion in
      cr_builder_v2.py and the local BEM/FEM field is left-right consistent
      with the Cr-method field.

    Parameters
    ----------
    x : float or array_like
        x coordinate on the boundary [m]
    T : float
        Period of the boundary [m]
    a : float
        Closed fraction of the period (0 < a < 1); same definition as
        A_SLIT in cr_builder_v2.py.  a = 0.5 means 50% closed, 50% open.
    gamma_closed : complex
        Normalized admittance of the closed part (default 0: rigid)
    gamma_open : complex
        Normalized admittance of the open part (default 1: characteristic
        admittance).  Unlike the mode-matching gamma_open = cos(theta_inc),
        this is an angle-independent constant.

    Returns
    -------
    gamma : complex ndarray, shape = x.shape
    """
    x_arr = np.atleast_1d(x).astype(float)
    # Mirror x to match the periodic structure used in cr_builder
    x_mod = np.mod(-x_arr, T)
    is_closed = x_mod < a * T
    gamma = np.where(is_closed, gamma_closed, gamma_open).astype(complex)
    return gamma


def gamma_case(case_label, x, T_slit, a_slit,
                gamma_open=1.0+0.0j, gamma_closed=0.0+0.0j):
    """
    Dispatch to the gamma(x) of the requested case.

    Parameters
    ----------
    case_label : str
        "case1" (specular) or "case2" (periodic slit)
    x : array_like
        x coordinate on the boundary
    T_slit, a_slit : float
        Slit period and closed fraction for Case 2 (ignored for Case 1)
    gamma_open, gamma_closed : complex
        Open/closed admittance for Case 2 (ignored for Case 1)

    Returns
    -------
    gamma : complex ndarray
    """
    if case_label == "case1":
        return gamma_specular(x)
    elif case_label == "case2":
        return gamma_periodic_slit(x, T_slit, a_slit,
                                    gamma_closed=gamma_closed,
                                    gamma_open=gamma_open)
    else:
        raise ValueError(f"Unknown case label: {case_label}")


# =============================================================================
# Angle-tuned variant (gamma_open(x) = cos theta_inc(x))
# =============================================================================
def gamma_periodic_slit_angle_tuned(x, T, a, source_pos, y_bc,
                                      gamma_closed=0.0+0.0j):
    """
    Case 2 local admittance tuned with the geometric angle of incidence
    from the point source to each boundary point:

        cos theta_inc(x) = |y_bc - ys| / sqrt((x - xs)^2 + (y_bc - ys)^2)
        gamma_open(x)    = cos theta_inc(x)
        gamma_closed(x)  = 0   (rigid, unchanged)

    This is the spatial-domain projection of the cr_builder relation
    gamma_open(kx) = cos theta_inc(kx); it agrees with the Cr method in the
    geometrical-acoustics (stationary-phase) limit.

    Relation to the reference solution / Cr method
      Cr method : gamma_open(kx) = cos theta_inc(kx) is set once as a
                  nonlocal BC in the wavenumber domain; the dependence on
                  source position and frequency is then handled
                  automatically by the linear kx operator.
      This function: the angle dependence is written explicitly as a
                  spatial function gamma_open(x), which requires the source
                  position source_pos and the boundary y_bc as inputs.  It
                  must be recomputed whenever the source moves or the
                  frequency changes, and superposition of several sources
                  is not straightforward.

    Parameters
    ----------
    x : array_like
        x coordinate on the boundary [m]
    T, a : float
        Slit period and closed fraction
    source_pos : (float, float)
        Point-source position (xs, ys) [m]
    y_bc : float
        y coordinate of the reflector boundary [m]
    gamma_closed : complex
        Admittance of the closed part (default 0: rigid)

    Returns
    -------
    gamma : complex ndarray, shape = x.shape
    """
    x_arr = np.atleast_1d(x).astype(float)
    xs, ys = float(source_pos[0]), float(source_pos[1])

    # Geometric incidence angle cos theta_inc(x) at each x
    dy = y_bc - ys
    dx = x_arr - xs
    cos_theta = np.abs(dy) / np.sqrt(dx**2 + dy**2)

    # Only the open part is angle dependent; the closed part stays rigid
    # (same periodicity test as gamma_periodic_slit)
    x_mod = np.mod(-x_arr, T)
    is_closed = x_mod < a * T

    gamma = np.where(is_closed,
                      gamma_closed,
                      cos_theta.astype(complex)).astype(complex)
    return gamma


def gamma_case_angle_tuned(case_label, x, T_slit, a_slit,
                            source_pos, y_bc,
                            gamma_closed=0.0+0.0j):
    """
    Dispatcher for the angle-tuned variant.

    Case 1 (specular) is unchanged, gamma = 0 (no angle dependence).
    Case 2 delegates to gamma_periodic_slit_angle_tuned.

    Parameters
    ----------
    case_label : str
    x : array_like
    T_slit, a_slit : float
    source_pos : (float, float)
        Point-source position
    y_bc : float
        y coordinate of the reflector
    gamma_closed : complex
    """
    if case_label == "case1":
        return gamma_specular(x)
    elif case_label == "case2":
        return gamma_periodic_slit_angle_tuned(
            x, T_slit, a_slit, source_pos, y_bc,
            gamma_closed=gamma_closed)
    else:
        raise ValueError(f"Unknown case label: {case_label}")


# =============================================================================
# Boundary integrals (Gauss-Legendre quadrature)
# =============================================================================
def integrate_edge_admittance_mass(x1, x2, gamma_func, n_gauss=5):
    """
    2x2 admittance-weighted mass matrix on the boundary edge [x1, x2]:

        M_edge[i, j] = int gamma(x) N_i(x) N_j(x) dl

    with linear shape functions N_1(xi) = (1-xi)/2, N_2(xi) = (1+xi)/2.
    gamma(x) may be discontinuous (a step function).  5-point Gauss-Legendre
    quadrature is adequate for a few steps per edge; for higher accuracy
    the edge should be split at the step locations.

    Parameters
    ----------
    x1, x2 : float
        End-point x coordinates of the edge [m]
    gamma_func : callable
        Returns gamma(x) for a scalar or 1-D array x
    n_gauss : int, default 5
        Number of Gauss-Legendre points

    Returns
    -------
    M_edge : (2, 2) complex ndarray
        Local admittance-weighted mass matrix
    """
    if n_gauss == 5:
        xi, w = _GL5_XI, _GL5_W
    else:
        xi, w = np.polynomial.legendre.leggauss(n_gauss)

    L = abs(x2 - x1)
    x_mid = 0.5 * (x1 + x2)
    x_half = 0.5 * (x2 - x1)

    # Quadrature points
    x_gp = x_mid + x_half * xi
    g_gp = gamma_func(x_gp)
    N1 = 0.5 * (1.0 - xi)
    N2 = 0.5 * (1.0 + xi)

    # Jacobian = L/2
    factor = w * g_gp * (L / 2.0)

    M11 = float(np.sum(factor.real * N1 * N1)) + 1j * float(np.sum(factor.imag * N1 * N1))
    M12 = float(np.sum(factor.real * N1 * N2)) + 1j * float(np.sum(factor.imag * N1 * N2))
    M22 = float(np.sum(factor.real * N2 * N2)) + 1j * float(np.sum(factor.imag * N2 * N2))

    M_edge = np.array([[M11, M12], [M12, M22]], dtype=complex)
    return M_edge


def integrate_element_admittance_diag(x1, x2, gamma_func, n_gauss=5):
    """
    Length-averaged gamma over the BEM element [x1, x2]:

        gamma_avg = (1/L) int gamma(x) dl

    Used by the collocation BEM when gamma is reduced to one scalar per
    element.  (A per-edge local integral would be more rigorous, but at the
    resolution used in the paper, M_FREQ ~ 35, the average is sufficiently
    accurate.)

    Parameters
    ----------
    x1, x2 : float
    gamma_func : callable
    n_gauss : int

    Returns
    -------
    gamma_avg : complex
    """
    if n_gauss == 5:
        xi, w = _GL5_XI, _GL5_W
    else:
        xi, w = np.polynomial.legendre.leggauss(n_gauss)

    x_mid = 0.5 * (x1 + x2)
    x_half = 0.5 * (x2 - x1)
    x_gp = x_mid + x_half * xi
    g_gp = gamma_func(x_gp)

    # int gamma dl / L = (1/2) sum w * gamma(x_gp)
    return 0.5 * np.sum(w * g_gp)


# =============================================================================
# Self-test (when run directly)
# =============================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("[test] local_impedance.py")

    # Case 1
    x = np.linspace(-2, 2, 200)
    g1 = gamma_case("case1", x, T_slit=0.2, a_slit=0.5)
    print(f"  case1: gamma range = [{g1.real.min()}, {g1.real.max()}]")

    # Case 2
    g2 = gamma_case("case2", x, T_slit=0.2, a_slit=0.5,
                     gamma_open=1.0)
    print(f"  case2: gamma unique values = {np.unique(g2.real)}")

    # Boundary edge integral
    M = integrate_edge_admittance_mass(0.0, 0.1,
                                        lambda x: gamma_case("case2", x, 0.2, 0.5))
    print(f"  edge [0, 0.1] admittance mass matrix:")
    print(f"    {M}")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x, g1.real, "b-", label=r"Case 1: $\gamma(x) = 0$")
    ax.plot(x, g2.real, "r-", label=r"Case 2: $\gamma(x) \in \{0, 1\}$")
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel(r"$\gamma(x)$ (normalized)")
    ax.set_title("Local impedance profile (v3 baseline)")
    ax.legend()
    ax.grid(True, linestyle=":")
    plt.tight_layout()
    plt.show()

    print("[test] OK")
