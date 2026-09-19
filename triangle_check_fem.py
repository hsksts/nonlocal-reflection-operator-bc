# -*- coding: utf-8 -*-
"""
triangle_check_fem.py — FEM "verification triangle" and ky-branch check
================================================================================
Reproduces on the FEM side the consistency check done for the BEM
(supplementary study, not part of the paper's figures):
  1) patch the mode-matching ky branch to the decaying one (+i*kappa) and
     build the references and Cr with it
  2) run the proposed FEM (angle-tuned Cr / fixed-gamma Cr) and the local FEM
  3) tabulate the error of each field against each reference
     (propagating-only C / with evanescent orders B; fixed-gamma versions
     C' / B'), split by distance band from the boundary and globally

Run from the code directory (existing ref_case*.npy / results/ are not
overwritten):
    python3 triangle_check_fem.py
Runtime: three FEM solves (2 proposed + 1 local), roughly 30-60 min.
Outputs: fem_triangle_results.txt, fields/fem_tri_*.npy
"""
import os
import sys
import time
import numpy as np

import sim_config as cfg
import mode_matching_utils as mmu

# --- 1) replace the ky branch by the decaying one (+i*kappa); this must be
#        done before the other modules are imported --------------------------
def _ky_decay(kx_val, k):
    kx_r = np.real(kx_val)
    if k**2 > kx_r**2:
        return np.sqrt(k**2 - kx_val**2 + 0j)
    return 1j * np.sqrt(kx_r**2 - k**2)
mmu.ky_complex = _ky_decay

import reference_solver_v2 as ref           # noqa: E402  (from-imports pick up the patched version)
import cr_builder_v2 as crb                 # noqa: E402
import fem_solver_v2_single_fixed as fem    # noqa: E402
import fem_solver_local_v3 as floc          # noqa: E402
from evanescent_check import mode_matching_b, angular_spectrum, synthesize  # noqa: E402
from scipy.special import hankel1           # noqa: E402

k, lam = cfg.K, cfg.LAM
T, a = 0.20, 0.50
M = 200
Mord = Nord = 2
os.makedirs("fields", exist_ok=True)
LOG = open("fem_triangle_results.txt", "w", encoding="utf-8")
def log(s=""):
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

XX, YY = np.meshgrid(cfg.OBS_X, cfg.OBS_Y)
Y1 = cfg.OBS_Y - cfg.Y_BC
# distance bands (m) above the boundary y = Y_BC
bands = [(0.05, 0.15), (0.15, 0.30), (0.30, 0.60), (0.60, 1.50), (1.50, 3.45)]

def band_err(p, r):
    out = []
    for y0, y1 in bands:
        m = (Y1 >= y0 - 1e-9) & (Y1 <= y1 + 1e-9)
        out.append(np.linalg.norm((p - r)[m, :]) / np.linalg.norm(r[m, :]))
    out.append(np.linalg.norm(p - r) / np.linalg.norm(r))
    return out
HDR = "".join(f"{f'[{y0},{y1}]':>12}" for y0, y1 in bands) + f"{'global':>10}"
def row(name, p, r):
    e = band_err(p, r)
    log(f"{name:>34}" + "".join(f"{v*100:>11.2f}%" for v in e[:-1]) + f"{e[-1]*100:>9.2f}%")

# --- 2) four reference solutions (decaying branch) --------------------------
log(f"=== FEM triangle check  f={cfg.FREQ:.0f} Hz  (ky branch: decay) ===")
t0 = time.perf_counter()
Y_eff = YY - cfg.Y_BC
p_inc = (1j/4.0) * hankel1(0, k*np.sqrt(XX**2 + YY**2))
x_bnd = np.linspace(XX.min(), XX.max(), 801)
pb = (1j/4.0) * hankel1(0, k*np.sqrt(x_bnd**2 + (0.0 - cfg.Y_BC)**2))
kx_s = 2*np.pi*np.linspace(-1/lam, 1/lam, 500)
A_kx = angular_spectrum(pb, x_bnd, kx_s)

def make_ref(gamma2_of_theta, include_ev):
    R_all = np.zeros((500, 2*Nord+1), dtype=complex)
    kxn_all = np.zeros((500, 2*Nord+1), dtype=complex)
    for i, kx0 in enumerate(kx_s):
        th = float(np.degrees(np.arcsin(np.clip(kx0/k, -1, 1))))
        R, kxn = mode_matching_b(kx0, k, T, a, Mord, Nord, 0.0,
                                 gamma2_of_theta(th), "decay")
        R_all[i], kxn_all[i] = R, kxn
    return p_inc + synthesize(R_all, kxn_all, A_kx, kx_s, k,
                              XX[0, :], Y_eff[:, 0], include_ev, "decay")

g_ang = lambda th: float(np.cos(np.radians(th)))   # paper model (slit opening admittance cos(theta)/Z0)
g_fix = lambda th: 1.0                              # fixed gamma (same boundary as the local model)
refs = {"C  (angle, prop)": make_ref(g_ang, False),
        "B  (angle, evan)": make_ref(g_ang, True),
        "C' (fixed, prop)": make_ref(g_fix, False),
        "B' (fixed, evan)": make_ref(g_fix, True)}
for nm, p in refs.items():
    np.save(f"fields/fem_tri_ref_{nm[:2].strip().replace(chr(39),'p')}.npy", p)
log(f"references built ({time.perf_counter()-t0:.1f} s)")

# consistency check against compute_field_slit (patched branch, propagating only)
p_chk = ref.compute_field_slit(XX, YY, 0.0, 0.0, k, lam, cfg.Y_BC, T=T, a=a,
                               M=Mord, N=Nord, N_kx_synth=500, N_x_bnd=801)
log(f"check: compute_field_slit(decay) vs C : "
    f"{np.linalg.norm(p_chk-refs['C  (angle, prop)'])/np.linalg.norm(p_chk):.2e}")

# --- 3) Cr matrices (decaying branch) ---------------------------------------
Cr_ang = crb.build_Cr_case2(k, lam, M, T, a, Mord, Nord)   # angle-tuned
kx_g = 2*np.pi*np.linspace(-1/lam, 1/lam, M)
Cr_fix = np.zeros((M, M), dtype=complex)
for i, kx0 in enumerate(kx_g):
    R, kxn = mode_matching_b(kx0, k, T, a, Mord, Nord, 0.0, 1.0, "decay")
    for j in range(2*Nord+1):
        kxo = float(np.real(kxn[j]))
        if abs(np.imag(kxn[j])) > 1e-8 or abs(kxo) > k*(1+1e-6):
            continue
        r_ = int(np.argmin(np.abs(kx_g - kxo)))
        if abs(R[j]) > abs(Cr_fix[r_, i]):
            Cr_fix[r_, i] = R[j]
log(f"||Cr_angle||2={np.linalg.svd(Cr_ang,compute_uv=False)[0]:.3f}  "
    f"||Cr_fixed||2={np.linalg.svd(Cr_fix,compute_uv=False)[0]:.3f}")

# --- 4) proposed FEM with the two Cr matrices -------------------------------
t0 = time.perf_counter()
sy = fem.setup_fem_system()
log(f"FEM system assembled ({time.perf_counter()-t0:.1f} s)")
fem._load_reference = lambda label, shape: None   # eps is computed here instead
fields = {}
for label, Cr in [("prop_angle", Cr_ang), ("prop_fixed", Cr_fix)]:
    t0 = time.perf_counter()
    res = fem._run_case("case2", Cr,
                        sy["points"], sy["triangles"],
                        sy["K_csr"], sy["M_csr"], sy["C_base_csr"],
                        sy["N_block"], sy["C_offset"],
                        cfg.OBS_X, cfg.OBS_Y, bnd_x_refl=sy["bnd_x_refl"])
    fields[label] = res.p_obs
    np.save(f"fields/fem_tri_{label}.npy", res.p_obs)
    log(f"FEM proposed [{label}] done ({time.perf_counter()-t0:.1f} s)")

# --- 5) local FEM (alternating gamma = 0/1, Case 2) -------------------------
import meshio, pathlib
t0 = time.perf_counter()
mesh = meshio.read(cfg.MESH_PATH)
pts = mesh.points[:, :2].copy(); tris = mesh.cells_dict["triangle"]
K_l, M_l = floc._build_KM(pts, tris)
floc._load_reference = lambda label, shape: None
res_l = floc._run_case("case2", pts, tris, K_l, M_l, cfg.OBS_X, cfg.OBS_Y)
fields["local"] = res_l.p_obs
np.save("fields/fem_tri_local.npy", res_l.p_obs)
log(f"FEM local done ({time.perf_counter()-t0:.1f} s)")

# --- 6) summary table --------------------------------------------------------
log(""); log(f"{'':>34}" + HDR)
log("--- paper model (angle-tuned boundary) ---")
row("proposed(angle) vs C (prop)", fields["prop_angle"], refs["C  (angle, prop)"])
row("proposed(angle) vs B (evan)", fields["prop_angle"], refs["B  (angle, evan)"])
row("local           vs C (prop)", fields["local"],      refs["C  (angle, prop)"])
row("local           vs B (evan)", fields["local"],      refs["B  (angle, evan)"])
log("--- fixed-gamma boundary (triangle: MM / local FEM / proposed) ---")
row("proposed(fixed) vs C' (prop)", fields["prop_fixed"], refs["C' (fixed, prop)"])
row("proposed(fixed) vs B' (evan)", fields["prop_fixed"], refs["B' (fixed, evan)"])
row("proposed(fixed) vs local FEM", fields["prop_fixed"], fields["local"])
row("local           vs C' (prop)", fields["local"],      refs["C' (fixed, prop)"])
row("local           vs B' (evan)", fields["local"],      refs["B' (fixed, evan)"])
log("[done]")
LOG.close()
