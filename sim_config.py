"""
sim_config.py
=============
Shared parameter file for the BEM / FEM solvers.

Edit the "User settings" section below; cr_builder_v2.py, bem_solver*.py and
fem_solver*.py import their parameters from here.  The last section holds the
parameters of the local-impedance reference solvers
(bem_solver_local_v3.py / fem_solver_local_v3.py).
"""

import numpy as np

# =============================================================================
# User settings
# =============================================================================

# -- File paths ---------------------------------------------------------------
#   Cr matrices for the M_FREQ sweep are named and saved automatically by
#   cr_builder_v2.py (e.g. Cr_case1_M020.npy, Cr_case2_M080.npy).
CR_DIR           = "."                              # directory holding the Cr files
MESH_PATH        = "rectangle2_pml3_fine_reordered.msh"  # FEM mesh
OUTPUT_DIR       = "results"                        # output folder for figures / CSV

# -- Cases to run -------------------------------------------------------------
#   1 = Case 1 (specular reflection), 2 = Case 2 (slit scattering), [1,2] = both
RUN_CASES = [1, 2]

# -- M_FREQ sweep -------------------------------------------------------------
#   M_FREQ_REF  : M used for the single-run computation and the field plots
#                 M_opt ~ 2L/lambda = 2*4.0/0.229 ~ 35 is the optimum
#                 (threshold beyond which the F matrix becomes rank deficient)
#   MFREQ_LIST  : list of M values to sweep
RUN_MFREQ_SWEEP = True
M_FREQ_REF  = 200
MFREQ_LIST  = [5, 20, 35, 50, 100, 150, 200]

# -- Number of boundary elements (spatial resolution) -------------------------
#   Chosen from the wavelength: lambda ~ 0.23 m, reflector 4 m
#   -> about 6-10 elements per wavelength -> ~120.
#   Kept fixed for both BEM and FEM (not changed during the M_FREQ sweep).
NB_FIXED = 120

# -- Figure output ------------------------------------------------------------
SAVE_FIGURES = True     # True: save PDF   False: show on screen only

# =============================================================================
# Physical constants (normally unchanged)
# =============================================================================
RHO  = 1.205        # air density [kg/m^3]
C    = 343.5        # speed of sound [m/s]
FREQ = 1500.0       # frequency [Hz]

OMEGA = 2.0 * np.pi * FREQ
K     = OMEGA / C
LAM   = C / FREQ    # wavelength [m]

# =============================================================================
# Geometry and observation points (normally unchanged)
# =============================================================================
REFLECTOR_LENGTH = 4.0
Y_BC             = -1.5     # y coordinate of the reflecting surface [m]
Y_TOL            = 1e-5     # tolerance for identifying boundary nodes

# -- Source strength ----------------------------------------------------------
#   Common source strength for all solvers (reference, BEM, FEM), in 2D
#   units (Pa*m equivalent).  It is the scale factor multiplying the 2D
#   Green's function (i/4) H0^(1)(kr).  The default 1.0 allows comparison
#   of absolute values.
SOURCE_AMPLITUDE = 1.0

SOURCE_POS = np.array([0.0, 0.0])

OBS_X = np.linspace(-2.0,  2.0,  81)
OBS_Y = np.linspace(-1.45, 1.95, 175)   # y: -1.5 .. 2 m (starting 0.05 m above the reflector)

# =============================================================================
# FEM PML (normally unchanged)
# =============================================================================
PML_THICKNESS = 1.0
SIGMA_MAX     = 50.0

# =============================================================================
# Local-impedance method parameters
# =============================================================================
#   Used by bem_solver_local_v3.py / fem_solver_local_v3.py, which impose
#   dp/dn + i*k*gamma(x)*p = 0 with the piecewise-constant gamma(x) defined here.
#
#   Important: T_SLIT_LOCAL and A_SLIT_LOCAL must equal T_SLIT and A_SLIT in
#   cr_builder_v2.py, otherwise the comparison with the Cr method is meaningless.
T_SLIT_LOCAL       = 0.20    # slit period [m]          (matches T_SLIT in cr_builder_v2.py)
A_SLIT_LOCAL       = 0.50    # closed (rigid) fraction  (matches A_SLIT in cr_builder_v2.py)
LOCAL_GAMMA_OPEN   = 1.0     # normalized admittance of the open part
                             #   1.0: characteristic admittance, independent of angle
                             #   (the most natural local approximation).  Mode matching
                             #   gives the angle-dependent cos(theta_inc); the local model
                             #   deliberately discards that angular dependence.
LOCAL_GAMMA_CLOSED = 0.0     # normalized admittance of the closed part (rigid: 0)

# =============================================================================
# Geometry-resolving BEM parameters (bem_solver_geom_v3.py)
# =============================================================================
#   BEM that resolves the periodic comb geometry explicitly, for a three-way
#   comparison with the Cr method and the local method.
#
#   Geometry: rigid bars and slits (cavities) alternate periodically.
#         Bar top = slit mouth = Y_BC, slit bottom = Y_BC - SLIT_DEPTH.
#         The slit bottom is anechoic (gamma = 1) to mimic a semi-infinite slit.
#
#   Choice of depth d: the evanescent decay length of the first higher-order
#         mode is ~0.063 m, so d >= 3*(1/kappa_1) ~ 0.2 m keeps the higher-mode
#         amplitude at the bottom below 5%.  d = lambda ~ 0.23 m is the
#         conservative default.
SLIT_DEPTH        = 0.23     # slit depth [m] (~ lambda, sufficient evanescent decay)
ELEM_SIZE_GEOM    = 0.025    # element size of the geometry-resolving BEM [m] (~ lambda/9, no corner refinement)

# =============================================================================
# Cr file naming convention (used by every script)
# =============================================================================
import os as _os

def cr_path(case_label: str, m_freq: int) -> str:
    """
    Return the path of a Cr file.
    Example: cr_path("case1", 80) -> "./Cr_case1_M080.npy"
    """
    return _os.path.join(CR_DIR, f"Cr_{case_label}_M{m_freq:03d}.npy")
