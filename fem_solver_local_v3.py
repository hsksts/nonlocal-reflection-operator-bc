"""
fem_solver_local_v3.py
======================
2D FEM Helmholtz solver with PML and a conventional local impedance boundary
condition.  Serves as the non-Cr baseline for comparison with the
wavenumber-domain (Cr) solver.

Boundary condition:
    dp/dn + i*k*gamma(x)*p = 0   on  y = y_bc, x in [x_l, x_r]
where gamma(x) is the periodic step function from local_impedance.py.
Outside the reflector (x < x_l or x > x_r) gamma = 1 (anechoic).

Difference from fem_solver_v2_single_fixed.py (Cr method):
  - Cr method: the nonlocal operator Cr -> Y -> F^H Y F is inserted into C.
  - This solver: gamma(x) is integrated with Gauss-Legendre quadrature on each
    boundary edge and the local boundary mass matrix is assembled directly
    (no F matrix, no kx domain).

Inputs  : sim_config.py, the FEM mesh (cfg.MESH_PATH),
          ref_<case>.npy (mode-matching reference, optional)
Outputs (in results/):
  fem_loc_case{1,2}_pobs.npy    pressure on the observation grid
  fem_loc_case{1,2}_pref.npy    reference field (mode-matching solution)
  fem_loc_case{1,2}.csv         (x, y, |p|) table
Run     : python fem_solver_local_v3.py

Sign convention: identical to the Cr solver.  FEM weak form
    K p - k^2 M p + (boundary term) = source
with the boundary term implemented as -i*k*rho*c*C.  For gamma = 1,
C = (1/rho c) M_b, so the weak form gains -i*k*M_b*p and the boundary acts as
an anechoic termination (reflection coefficient R = 0).
"""

import os
import pathlib
import time
from dataclasses import dataclass
from typing import Optional, Callable

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, LinearTriInterpolator
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import meshio

import sim_config as cfg
import plot_utils as pu
import local_impedance as locimp

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "figure.dpi": 150})


# =============================================================================
# Data class
# =============================================================================
@dataclass
class FEMLocResult:
    case_label : str
    p_obs      : np.ndarray
    obs_xx     : np.ndarray
    obs_yy     : np.ndarray
    p_ref      : Optional[np.ndarray] = None
    eps_L2     : Optional[float]      = None
    eps_L2_mag : Optional[float]      = None
    elapsed_s  : float                = 0.0


# =============================================================================
# Reference solution and error measures
# =============================================================================
def _load_reference(case_label, shape):
    fname = f"ref_{case_label}.npy"
    if pathlib.Path(fname).exists():
        arr = np.load(fname).astype(np.complex128)
        if arr.shape == shape:
            return arr
        print(f"  [warn] ref shape {arr.shape} != {shape}")
    return None


def _rel_l2(p, p_ref):
    """Relative L2 error of the complex pressure field (paper Eq. (68))"""
    pc    = np.asarray(p,     dtype=np.complex128).ravel()
    rc    = np.asarray(p_ref, dtype=np.complex128).ravel()
    mask  = ~np.isnan(pc) & ~np.isnan(rc)
    denom = np.linalg.norm(rc[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pc - rc)[mask]) / denom)


def _rel_l2_mag(p, p_ref):
    """Amplitude-based relative L2 error (diagnostic)"""
    pa    = np.abs(p).ravel()
    refa  = np.abs(p_ref).ravel()
    mask  = ~np.isnan(pa) & ~np.isnan(refa)
    denom = np.linalg.norm(refa[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pa - refa)[mask]) / denom)


# =============================================================================
# Boundary matrix C from a position-dependent gamma(x)
# =============================================================================
def _build_C_local(points, triangles,
                   y_bc, y_tol,
                   x_l_refl, x_r_refl,
                   gamma_reflector_func,
                   gamma_outside=1.0+0.0j):
    """
    Assemble the boundary mass matrix C on y = y_bc with a position-dependent
    admittance gamma(x).

    C[i, j] = int_{edges} Y_SI(x) N_i(x) N_j(x) dl
            = int_{edges} (gamma(x)/rho c) N_i(x) N_j(x) dl

    gamma at position x:
      x_l_refl <= x <= x_r_refl   -> gamma_reflector_func(x)
      x < x_l_refl or x > x_r_refl -> gamma_outside (default 1: anechoic)

    Parameters
    ----------
    points : (N, 2) ndarray
        Node coordinates
    triangles : (Nt, 3) int ndarray
        Node indices of the triangular elements
    y_bc : float
        y coordinate of the boundary
    y_tol : float
        Tolerance for identifying boundary nodes
    x_l_refl, x_r_refl : float
        x extent of the reflector
    gamma_reflector_func : callable
        Function returning gamma(x) on the reflector
    gamma_outside : complex
        gamma outside the reflector (default 1: anechoic)

    Returns
    -------
    C : scipy.sparse.csr_matrix (num_nodes, num_nodes)
        Boundary mass matrix of the weak form (includes Y_SI = gamma/(rho c))
    edges_info : dict
        Diagnostics (number of edges, reflector edges, ...)
    """
    num_nodes = points.shape[0]
    rho_c     = cfg.RHO * cfg.C

    boundary_nodes = np.where(np.abs(points[:, 1] - y_bc) < y_tol)[0]
    bnd_set        = set(boundary_nodes.tolist())

    # Extract boundary edges
    edges = []
    for tri in triangles:
        for e in [(0, 1), (1, 2), (2, 0)]:
            n1, n2 = int(tri[e[0]]), int(tri[e[1]])
            if n1 in bnd_set and n2 in bnd_set:
                edges.append(tuple(sorted((n1, n2))))
    edges = list(set(edges))

    # Classify edges as inside / outside the reflector
    n_refl_edges  = 0
    n_outer_edges = 0

    C_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)

    for n1, n2 in edges:
        x1 = points[n1, 0]
        x2 = points[n2, 0]
        x_mid = 0.5 * (x1 + x2)
        length = abs(x2 - x1)  # edge lies on y = y_bc, so only x matters

        # Order the nodes so that x1 < x2 for the integration
        if x1 > x2:
            x1, x2 = x2, x1
            n_a, n_b = n2, n1
        else:
            n_a, n_b = n1, n2

        if x_l_refl - y_tol <= x_mid <= x_r_refl + y_tol:
            # On the reflector: Gauss-Legendre integration of gamma(x)
            M_edge_gamma = locimp.integrate_edge_admittance_mass(
                x1, x2, gamma_reflector_func, n_gauss=5)
            n_refl_edges += 1
        else:
            # Outside the reflector: constant gamma = gamma_outside (anechoic = 1)
            # int gamma N_i N_j dl = gamma (L/6) [[2,1],[1,2]]
            M_edge_gamma = (length / 6.0) * np.array(
                [[2.0, 1.0], [1.0, 2.0]], dtype=complex) * gamma_outside
            n_outer_edges += 1

        # Convert to Y_SI = gamma/(rho c)
        M_edge_Y = M_edge_gamma / rho_c

        # Assemble
        C_lil[n_a, n_a] += M_edge_Y[0, 0]
        C_lil[n_a, n_b] += M_edge_Y[0, 1]
        C_lil[n_b, n_a] += M_edge_Y[1, 0]
        C_lil[n_b, n_b] += M_edge_Y[1, 1]

    info = {
        "n_boundary_nodes": len(boundary_nodes),
        "n_edges_total"   : len(edges),
        "n_edges_reflect" : n_refl_edges,
        "n_edges_outer"   : n_outer_edges,
    }

    return C_lil.tocsr(), info


# =============================================================================
# Assembly of K and M (identical to the Cr solver)
# =============================================================================
def _s_factor(coord, lo, hi, k, t, sm=50.0, left=True, right=True):
    s = 0.0
    if left  and coord < lo + t:
        s += sm * ((lo + t - coord) / t) ** 2
    if right and coord > hi - t:
        s += sm * ((coord - (hi - t)) / t) ** 2
    return 1.0 + 1j * s / k


def _build_KM(points, triangles):
    """Assemble the stiffness and mass matrices K, M including the PML"""
    num_nodes = points.shape[0]
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    K_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)
    M_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)

    for tri in triangles:
        idx    = tri
        coords = points[idx]
        x_c, y_c = coords.mean(axis=0)

        s_x = _s_factor(x_c, x_min, x_max, cfg.K, cfg.PML_THICKNESS,
                        left=True, right=True)
        s_y = _s_factor(y_c, y_min, y_max, cfg.K, cfg.PML_THICKNESS,
                        left=False, right=True)
        s   = s_x * s_y

        area = 0.5 * abs(np.linalg.det([
            [1, coords[0, 0], coords[0, 1]],
            [1, coords[1, 0], coords[1, 1]],
            [1, coords[2, 0], coords[2, 1]],
        ]))
        grad = np.array([
            [coords[1, 1] - coords[2, 1],
             coords[2, 1] - coords[0, 1],
             coords[0, 1] - coords[1, 1]],
            [coords[2, 0] - coords[1, 0],
             coords[0, 0] - coords[2, 0],
             coords[1, 0] - coords[0, 0]],
        ]) / (2 * area)

        Ke = (grad.T @ grad) * area / s
        Me = (area / 12.0) * (np.ones((3, 3)) + np.eye(3))

        for i in range(3):
            for j in range(3):
                K_lil[idx[i], idx[j]] += Ke[i, j]
                M_lil[idx[i], idx[j]] += Me[i, j]

    return K_lil.tocsr(), M_lil.tocsr()


# =============================================================================
# Single-case run
# =============================================================================
def _make_gamma_func(case_label: str) -> Callable:
    """Return the gamma(x) function for the given case label"""
    def _gamma(x):
        return locimp.gamma_case(
            case_label, x,
            T_slit=cfg.T_SLIT_LOCAL,
            a_slit=cfg.A_SLIT_LOCAL,
            gamma_open=cfg.LOCAL_GAMMA_OPEN,
            gamma_closed=cfg.LOCAL_GAMMA_CLOSED,
        )
    return _gamma


def _run_case(case_label,
              points, triangles,
              K_mat, M_mat,
              obs_xx, obs_yy):
    """Run the local-impedance FEM for one case"""
    t0 = time.perf_counter()

    # Assemble C with the position-dependent gamma(x)
    gamma_func = _make_gamma_func(case_label)
    x_l = -cfg.REFLECTOR_LENGTH / 2.0
    x_r =  cfg.REFLECTOR_LENGTH / 2.0
    C_csr, edge_info = _build_C_local(
        points, triangles,
        y_bc=cfg.Y_BC, y_tol=cfg.Y_TOL,
        x_l_refl=x_l, x_r_refl=x_r,
        gamma_reflector_func=gamma_func,
        gamma_outside=1.0 + 0.0j,
    )

    # System matrix
    A = K_mat - 1j * cfg.K * cfg.RHO * cfg.C * C_csr - (cfg.K ** 2) * M_mat

    # Source
    num_nodes = points.shape[0]
    b         = np.zeros(num_nodes, dtype=np.complex128)
    source_idx = np.argmin(np.linalg.norm(points - cfg.SOURCE_POS, axis=1))
    b[source_idx] = 1.0

    # Solve
    phi = spsolve(A.tocsr(), b)
    p   = phi   # as in the Cr solver: p = phi (scale = (i/4) H0)

    # Interpolate onto the observation grid
    XX, YY = np.meshgrid(obs_xx, obs_yy)
    triang = Triangulation(points[:, 0], points[:, 1], triangles)
    interp_re = LinearTriInterpolator(triang, np.real(p))
    interp_im = LinearTriInterpolator(triang, np.imag(p))
    p_obs = np.array(interp_re(XX, YY)) + 1j * np.array(interp_im(XX, YY))

    elapsed = time.perf_counter() - t0

    p_ref = _load_reference(case_label, p_obs.shape)
    if p_ref is None:
        print(f"  [warn] no reference solution for {case_label}  (expected shape={p_obs.shape})")

    eps     = _rel_l2(p_obs, p_ref)     if p_ref is not None else None
    eps_mag = _rel_l2_mag(p_obs, p_ref) if p_ref is not None else None

    print(f"     edges: total={edge_info['n_edges_total']}, "
          f"reflector={edge_info['n_edges_reflect']}, "
          f"outer={edge_info['n_edges_outer']}")

    return FEMLocResult(
        case_label=case_label,
        p_obs=p_obs, obs_xx=obs_xx, obs_yy=obs_yy,
        p_ref=p_ref, eps_L2=eps, eps_L2_mag=eps_mag, elapsed_s=elapsed,
    )


# =============================================================================
# Plotting and export
# =============================================================================
def _plot_fields(results, save_dir):
    for res in results:
        vmax = pu.get_unified_vmax(res.case_label, res.p_obs)

        pu.save_field_figure(
            res.p_obs, res.obs_xx, res.obs_yy,
            case_label=res.case_label, solver="FEM_loc",
            vmax=vmax, save_dir=save_dir,
            M_freq=None, eps_L2=res.eps_L2)

        if res.p_ref is not None:
            pu.save_diff_figure(
                res.p_obs, res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="FEM_loc",
                diff_vmax=vmax, save_dir=save_dir,
                eps_L2=res.eps_L2)


def _export_csv(res, save_dir):
    XX, YY = np.meshgrid(res.obs_xx, res.obs_yy)
    data   = np.column_stack([XX.ravel(), YY.ravel(), np.abs(res.p_obs).ravel()])
    os.makedirs(save_dir, exist_ok=True)
    fpath  = os.path.join(save_dir, f"fem_loc_{res.case_label}.csv")
    np.savetxt(fpath, data, delimiter=",",
                header="x,y,|p|", comments="", fmt="%.6e")
    print(f"  [csv] saved -> {fpath}")


def _export_npy(res, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    stem = f"fem_loc_{res.case_label}"
    np.save(os.path.join(save_dir, f"{stem}_pobs.npy"), res.p_obs)
    if res.p_ref is not None:
        np.save(os.path.join(save_dir, f"{stem}_pref.npy"), res.p_ref)
    print(f"  [npy] saved -> {stem}_pobs.npy")


# =============================================================================
# Entry point
# =============================================================================
if __name__ == "__main__":

    run_cases      = cfg.RUN_CASES
    save_dir       = cfg.OUTPUT_DIR
    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y
    case_names     = {1: "case1", 2: "case2"}

    # Read the mesh
    if not pathlib.Path(cfg.MESH_PATH).exists():
        raise FileNotFoundError(f"Mesh not found: {cfg.MESH_PATH}")
    mesh      = meshio.read(cfg.MESH_PATH)
    points    = mesh.points[:, :2].copy()
    triangles = mesh.cells_dict["triangle"]
    print(f"[info] nodes={points.shape[0]}, elements={len(triangles)}")

    # Assemble K, M
    print("[info] assembling K, M ...", end=" ", flush=True)
    t0 = time.perf_counter()
    K_csr, M_csr = _build_KM(points, triangles)
    print(f"done ({time.perf_counter() - t0:.1f} s)")

    print(f"\n{'='*60}")
    print(f"  FEM (local impedance) - baseline solver")
    print(f"  gamma_open  = {cfg.LOCAL_GAMMA_OPEN}")
    print(f"  gamma_closed= {cfg.LOCAL_GAMMA_CLOSED}")
    print(f"  Case 2: T = {cfg.T_SLIT_LOCAL} m, a = {cfg.A_SLIT_LOCAL}")
    print(f"  gamma(x) integrated per boundary edge with 5-point Gauss-Legendre")
    print(f"  system: A = K - i*k*rho*c*C(gamma(x)) - k^2*M")
    print(f"{'='*60}\n")

    results = []
    for case_id in run_cases:
        label = case_names[case_id]
        print(f"  {label} ...", flush=True)
        res = _run_case(label, points, triangles, K_csr, M_csr,
                        obs_xx, obs_yy)
        results.append(res)
        eps_str = f"eps_L2(cx)={res.eps_L2:.4f}" if res.eps_L2 is not None else "no reference"
        mag_str = f", eps_L2(mag)={res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else ""
        print(f"     done ({res.elapsed_s:.1f} s,  {eps_str}{mag_str})")
        _export_csv(res, save_dir)
        _export_npy(res, save_dir)

    _plot_fields(results, save_dir)

    # Summary
    print(f"\n{'-'*60}")
    print(f"  FEM local-impedance method: summary")
    print(f"{'-'*60}")
    print(f"  {'Case':<8}  {'eps_L2(cx)':>12}  {'eps_L2(mag)':>12}  {'t [s]':>8}")
    for res in results:
        eps_str = f"{res.eps_L2:.4f}"     if res.eps_L2     is not None else "  N/A"
        mag_str = f"{res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else "  N/A"
        print(f"  {res.case_label:<8}  {eps_str:>12}  {mag_str:>12}  {res.elapsed_s:>8.1f}")

    print("\n[done]")
