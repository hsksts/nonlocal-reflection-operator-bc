"""
fem_solver_v2_single_fixed.py
=============================
2D FEM Helmholtz solver with PML and a wavenumber-domain nonlocal admittance
boundary condition.  Single run at M = M_FREQ_REF.

Inputs  : sim_config.py (parameters), the FEM mesh (cfg.MESH_PATH),
          Cr_<case>_M<M>.npy from cr_builder_v2.py,
          ref_<case>.npy from reference_solver_v2.py (optional, for errors)
Outputs : fem_<case>_M<M>.csv / _pobs.npy / _pref.npy and field / difference
          figures in cfg.OUTPUT_DIR
Run     : python fem_solver_v2_single_fixed.py
          (fem_solver_v2_sweep_fixed.py imports setup_fem_system / _run_case
          from this file for the M_FREQ sweep.)

Notes on the formulation
------------------------
* The FEM system (K - k^2 M) p = b is the direct discretization of the weak
  form of the Helmholtz equation, so the unknown is the pressure p itself,
  not a velocity potential.  With b[source] = 1 the solution is
  p ~ (i/4) H0 (2D Green's function), on the same scale as the reference
  solution.  Hence p = phi; multiplying by i*rho*omega would be wrong
  (it scales the field by ~11357 and gives eps ~ 11300).

* Complex L2 error of the FEM: linear triangles have numerical dispersion, so
  even when the amplitude error is small the phase error accumulates.  At
  20 elements per wavelength the phase error is a few percent per wavelength;
  integrated over the whole field the complex L2 error exceeds the
  amplitude-based L2 error (e.g. Case 1: amplitude ~5%, complex ~13%).  This
  is a property of first-order elements, not a bug.

* Sign conventions (checked against the paper):
  Y = -KY (Cr - I) pinv(Cr + I) = diag(k_perp/k) (I - Cr)(I + Cr)^-1 matches
  the wall-facing convention B = B0 (I - Cr)(I + Cr)^-1 of Eq. (21)
  (the code uses Z0 normalization: Y = Z0 * B_paper).
  The system A = K - i*rho*c*k*C - k^2 M corresponds to (K - omega^2 M - i
  rho omega C_hat) of Eq. (32), since i*rho*omega = i*rho*c*k.
  block = S_b (= IntegralN) @ B_hat corresponds to C_hat_Gamma = S_b B_hat,
  Eq. (31).
  Passivity: on the absorbing side Re(Y) >= 0, so the -i*rho*c*k*C term acts
  as damping under the exp(-i omega t) convention.
"""

import os
import pathlib
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, LinearTriInterpolator
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import meshio

import sim_config as cfg
import plot_utils as pu

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "figure.dpi": 150})


# =============================================================================
# Data class
# =============================================================================
@dataclass
class FEMResult:
    case_label : str
    M_freq     : int
    N_block    : int
    C_offset   : int
    p_obs      : np.ndarray
    obs_xx     : np.ndarray
    obs_yy     : np.ndarray
    p_ref      : Optional[np.ndarray] = None
    eps_L2     : Optional[float]      = None   # complex-field L2 error (paper Eq. 68)
    eps_L2_mag : Optional[float]      = None   # amplitude-based error (diagnostic)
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
    pa    = np.abs(p).ravel()
    refa  = np.abs(p_ref).ravel()
    mask  = ~np.isnan(pa) & ~np.isnan(refa)
    denom = np.linalg.norm(refa[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pa - refa)[mask]) / denom)


# =============================================================================
# Single-case run
# =============================================================================
def _run_case(case_label, Cr,
              points, triangles,
              K_mat, M_mat, C_base_csr,
              N_block, C_offset,
              obs_xx, obs_yy,
              bnd_x_refl=None):
    """
    Parameters
    ----------
    C_base_csr : scipy.sparse.csr_matrix
        Base boundary matrix (CSR; it is copied on every call, so CSR is
        the efficient format).
    bnd_x_refl : array-like or None
        x coordinates of the boundary nodes on the reflector (sorted).
        When given, the actual mesh coordinates are used for the
        Fourier basis instead of a uniform linspace.
    """
    t0 = time.perf_counter()

    # -- Build the admittance operator Y ---------------------------------
    Cr_     = np.nan_to_num(Cr, nan=0.0).astype(np.complex128)
    Nfreq   = Cr_.shape[0]
    kx      = 2 * np.pi * np.linspace(-1/cfg.LAM, 1/cfg.LAM, Nfreq)
    ky      = np.sqrt(cfg.K**2 - kx**2 + 0j)
    I_freq  = np.eye(Nfreq, dtype=np.complex128)
    KY      = np.diag(ky / cfg.K)
    Y       = -KY @ (Cr_ - I_freq) @ np.linalg.pinv(Cr_ + I_freq)

    # x coordinates of the boundary nodes
    if bnd_x_refl is not None and len(bnd_x_refl) == N_block:
        x = np.sort(bnd_x_refl)
    else:
        dx = cfg.REFLECTOR_LENGTH / N_block
        x  = np.linspace(
            -cfg.REFLECTOR_LENGTH / 2.0 + dx / 2.0,
             cfg.REFLECTOR_LENGTH / 2.0 - dx / 2.0,
            N_block
        )

    frequencies = np.linspace(-1/cfg.LAM, 1/cfg.LAM, Nfreq)
    basis_matrix  = np.exp(-2j * np.pi * np.outer(frequencies, x))
    # Normalization: use the weights of the continuous Fourier pair.
    #   The forward transform F (x -> f) carries the spatial step dx and the
    #   inverse transform Finv (f -> x) carries the wavenumber step df.  With
    #   these weights the scale of block = IntegralN @ Finv @ Y @ F does not
    #   depend on the number of wavenumber samples Nfreq (= M).  A sqrt(N_block)
    #   normalization would instead make block grow in proportion to M
    #   (only coincidentally acceptable at M = 35, and Case 2 breaks down for
    #   larger M).  With the physical weights, M can be increased to improve
    #   accuracy.
    dx_b = (x[-1] - x[0]) / (len(x) - 1) if len(x) > 1 else 1.0
    df_b = frequencies[1] - frequencies[0] if Nfreq > 1 else 1.0
    F    = basis_matrix * dx_b              # x -> f  (dx weight)
    Finv = basis_matrix.conj().T * df_b     # f -> x  (df weight)

    # -- Overwrite the boundary block of C ---------------------------------
    # Convert CSR to lil for block assignment, then back to CSR
    C = C_base_csr.tolil()

    IntegralN = C[0:N_block, 0:N_block]
    block     = np.array((IntegralN @ Finv) @ Y @ F)

    C[C_offset : C_offset+N_block,
      C_offset : C_offset+N_block] = block

    # -- System matrix -----------------------------------------------------
    C_csr = C.tocsr()
    A = K_mat - 1j * cfg.K * cfg.RHO * cfg.C * C_csr - (cfg.K**2) * M_mat

    # -- Source ------------------------------------------------------------
    num_nodes  = points.shape[0]
    b          = np.zeros(num_nodes, dtype=np.complex128)
    source_idx = np.argmin(np.linalg.norm(points - cfg.SOURCE_POS, axis=1))
    b[source_idx] = 1.0

    # -- Solve -------------------------------------------------------------
    phi = spsolve(A.tocsr(), b)

    # p = phi:
    #   the FEM solves (K - k^2 M) p = b with a unit nodal load, so the
    #   solution is p ~ (i/4) H0, on the same scale as the reference solution.
    #   Multiplying by i*rho*omega (~11357) would be wrong (eps ~ 11300).
    p = phi

    # -- Interpolate onto the observation grid ------------------------------
    XX, YY = np.meshgrid(obs_xx, obs_yy)
    triang = Triangulation(points[:,0], points[:,1], triangles)
    interp_re = LinearTriInterpolator(triang, np.real(p))
    interp_im = LinearTriInterpolator(triang, np.imag(p))
    p_obs  = np.array(interp_re(XX, YY)) + 1j * np.array(interp_im(XX, YY))

    elapsed = time.perf_counter() - t0
    p_ref   = _load_reference(case_label, p_obs.shape)
    if p_ref is None:
        print(f"  [warn] no reference solution for {case_label}  (expected shape={p_obs.shape})")

    eps     = _rel_l2(p_obs, p_ref)     if p_ref is not None else None
    eps_mag = _rel_l2_mag(p_obs, p_ref) if p_ref is not None else None

    return FEMResult(
        case_label=case_label, M_freq=Nfreq,
        N_block=N_block, C_offset=C_offset,
        p_obs=p_obs, obs_xx=obs_xx, obs_yy=obs_yy,
        p_ref=p_ref, eps_L2=eps, eps_L2_mag=eps_mag, elapsed_s=elapsed,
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
            case_label=res.case_label, solver="FEM",
            vmax=vmax, save_dir=save_dir,
            M_freq=res.M_freq, eps_L2=res.eps_L2)

        if res.p_ref is not None:
            pu.save_diff_figure(
                res.p_obs, res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="FEM",
                diff_vmax=vmax, save_dir=save_dir,
                eps_L2=res.eps_L2)


def _export_csv(res, save_dir):
    XX, YY = np.meshgrid(res.obs_xx, res.obs_yy)
    data   = np.column_stack([XX.ravel(), YY.ravel(), np.abs(res.p_obs).ravel()])
    os.makedirs(save_dir, exist_ok=True)
    fpath  = os.path.join(save_dir, f"fem_{res.case_label}_M{res.M_freq:03d}.csv")
    np.savetxt(fpath, data, delimiter=",", header="x,y,|p|", comments="", fmt="%.6e")
    print(f"  [csv] saved -> {fpath}")


def _export_npy(res, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    stem = f"fem_{res.case_label}_M{res.M_freq:03d}"
    np.save(os.path.join(save_dir, f"{stem}_pobs.npy"), res.p_obs)
    if res.p_ref is not None:
        np.save(os.path.join(save_dir, f"{stem}_pref.npy"), res.p_ref)
    print(f"  [npy] saved -> {stem}_pobs.npy")


# =============================================================================
# Shared preprocessing (called by both the single and the sweep runner)
# =============================================================================
def setup_fem_system():
    """Read the mesh, assemble K/M with PML, assemble the boundary matrix C,
    and detect the reflector block (N_block, C_offset, bnd_x_refl).

    This preprocessing takes a few minutes and is shared by the single and
    sweep runners.

    Returns
    -------
    dict : points, triangles, K_csr, M_csr, C_base_csr,
           N_block, C_offset, bnd_x_refl, num_nodes
    """
    # -- 1. Read the mesh ------------------------------------------------------
    if not pathlib.Path(cfg.MESH_PATH).exists():
        raise FileNotFoundError(f"Mesh not found: {cfg.MESH_PATH}")
    mesh      = meshio.read(cfg.MESH_PATH)
    points    = mesh.points[:, :2].copy()
    triangles = mesh.cells_dict["triangle"]
    num_nodes = points.shape[0]
    print(f"[info] nodes={num_nodes}, elements={len(triangles)}")

    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    # -- 2. PML stretching factor ----------------------------------------------
    def s_factor(coord, lo, hi, k, t, sm=50.0, left=True, right=True):
        s = 0.0
        if left  and coord < lo + t:
            s += sm * ((lo + t - coord) / t)**2
        if right and coord > hi - t:
            s += sm * ((coord - (hi - t)) / t)**2
        return 1.0 + 1j * s / k

    # -- 3. Assemble K and M ---------------------------------------------------
    print("[info] assembling K, M ...", end=" ", flush=True)
    t0 = time.perf_counter()

    K_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)
    M_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)

    for tri in triangles:
        idx    = tri
        coords = points[idx]
        x_c, y_c = coords.mean(axis=0)

        s_x = s_factor(x_c, x_min, x_max, cfg.K, cfg.PML_THICKNESS,
                       left=True, right=True)
        s_y = s_factor(y_c, y_min, y_max, cfg.K, cfg.PML_THICKNESS,
                       left=False, right=True)
        s    = s_x * s_y

        area = 0.5 * abs(np.linalg.det([
            [1, coords[0,0], coords[0,1]],
            [1, coords[1,0], coords[1,1]],
            [1, coords[2,0], coords[2,1]],
        ]))
        grad = np.array([
            [coords[1,1]-coords[2,1], coords[2,1]-coords[0,1], coords[0,1]-coords[1,1]],
            [coords[2,0]-coords[1,0], coords[0,0]-coords[2,0], coords[1,0]-coords[0,0]],
        ]) / (2 * area)

        Ke = (grad.T @ grad) * area / s
        Me = (area / 12.0) * (np.ones((3,3)) + np.eye(3))

        for i in range(3):
            for j in range(3):
                K_lil[idx[i], idx[j]] += Ke[i, j]
                M_lil[idx[i], idx[j]] += Me[i, j]

    # Keep CSR copies (faster for the subsequent operations)
    K_csr = K_lil.tocsr()
    M_csr = M_lil.tocsr()
    del K_lil, M_lil
    print(f"done ({time.perf_counter()-t0:.1f} s)")

    # -- 3-2. Assemble C -------------------------------------------------------
    print("[info] assembling C ...", end=" ", flush=True)
    R1         = 0.0
    admittance = -(R1-1) / ((R1+1) * cfg.RHO * cfg.C)
    tol        = cfg.Y_TOL
    y_bc       = cfg.Y_BC

    boundary_nodes = np.where(np.abs(points[:, 1] - y_bc) < tol)[0]
    bnd_set        = set(boundary_nodes.tolist())

    edges = []
    for tri in triangles:
        for e in [(0,1),(1,2),(2,0)]:
            n1, n2 = int(tri[e[0]]), int(tri[e[1]])
            if n1 in bnd_set and n2 in bnd_set:
                edges.append(tuple(sorted((n1, n2))))
    edges = list(set(edges))

    C_base_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)
    for n1, n2 in edges:
        length   = np.linalg.norm(points[n2] - points[n1])
        Ce_local = (length/6.0) * np.array([[2,1],[1,2]], dtype=np.complex128) * admittance
        C_base_lil[n1, n1] += Ce_local[0, 0]
        C_base_lil[n1, n2] += Ce_local[0, 1]
        C_base_lil[n2, n1] += Ce_local[1, 0]
        C_base_lil[n2, n2] += Ce_local[1, 1]

    # Keep a CSR copy (copy() is fast)
    C_base_csr = C_base_lil.tocsr()
    del C_base_lil
    print(f"done  (admittance={admittance:.4e})")

    # -- Derive N_block, C_offset, bnd_x_refl from the mesh --------------------
    x_l   = -cfg.REFLECTOR_LENGTH / 2.0
    x_r   =  cfg.REFLECTOR_LENGTH / 2.0
    bnd_x = points[boundary_nodes, 0]

    refl_mask   = (bnd_x >= x_l - tol) & (bnd_x <= x_r + tol)
    bnd_x_refl  = np.sort(bnd_x[refl_mask])   # actual node x coordinates
    N_block     = len(bnd_x_refl)
    C_offset    = int(np.sum(bnd_x < x_l - tol))

    print(f"[info] boundary nodes: {len(boundary_nodes)}")
    print(f"[info] N_block={N_block}")
    print(f"[info] C_offset={C_offset}")

    return dict(points=points, triangles=triangles,
                K_csr=K_csr, M_csr=M_csr, C_base_csr=C_base_csr,
                N_block=N_block, C_offset=C_offset,
                bnd_x_refl=bnd_x_refl, num_nodes=num_nodes)


# =============================================================================
# Entry point
# =============================================================================
if __name__ == "__main__":

    run_cases      = cfg.RUN_CASES
    save_dir       = cfg.OUTPUT_DIR
    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y
    case_names     = {1: "case1", 2: "case2"}

    fem = setup_fem_system()
    points, triangles        = fem["points"], fem["triangles"]
    K_csr, M_csr, C_base_csr = fem["K_csr"], fem["M_csr"], fem["C_base_csr"]
    N_block, C_offset        = fem["N_block"], fem["C_offset"]
    bnd_x_refl               = fem["bnd_x_refl"]

    # -- Load Cr ---------------------------------------------------------------
    Cr_dict = {}
    for case_id in run_cases:
        label = case_names[case_id]
        path  = cfg.cr_path(label, cfg.M_FREQ_REF)
        if not pathlib.Path(path).exists():
            print(f"[warn] {path} not found (run cr_builder_v2.py first)")
            continue
        Cr_dict[label] = np.load(path).astype(np.complex128)
        print(f"[info] loaded Cr: {label}  M={cfg.M_FREQ_REF}  {path}")

    if not Cr_dict:
        raise FileNotFoundError("No Cr file found. Run cr_builder_v2.py first.")

    print(f"\n{'='*60}")
    print(f"  FEM run  M_FREQ={cfg.M_FREQ_REF}")
    print(f"  p = phi  (direct pressure solution, scale consistent with (i/4)H0)")
    print(f"  C overwrite: C[0:{N_block},0:{N_block}] -> "
          f"C[{C_offset}:{C_offset+N_block}, {C_offset}:{C_offset+N_block}]")
    print(f"  system: A = K - i*k*rho*c*C - k^2*M")
    print(f"{'='*60}")

    results = []
    for label, Cr in Cr_dict.items():
        print(f"  {label} ...", end=" ", flush=True)
        res = _run_case(label, Cr,
                        points, triangles,
                        K_csr, M_csr, C_base_csr,
                        N_block, C_offset,
                        obs_xx, obs_yy,
                        bnd_x_refl=bnd_x_refl)
        results.append(res)
        eps_str = f"eps_L2(cx)={res.eps_L2:.4f}" if res.eps_L2 is not None else "no reference"
        mag_str = f", eps_L2(mag)={res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else ""
        print(f"done ({res.elapsed_s:.1f} s,  {eps_str}{mag_str})")
        _export_csv(res, save_dir)
        _export_npy(res, save_dir)

    _plot_fields(results, save_dir)

    print("\n[done]  For the M sweep run fem_solver_v2_sweep_fixed.py.")
