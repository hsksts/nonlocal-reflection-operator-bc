# -*- coding: utf-8 -*-
"""
fem_solver_v2_sweep_fixed.py
============================
M_FREQ sweep of the FEM solver (physical Fourier normalization).

The boundary block = IntegralN @ Finv @ Y @ F uses the continuous Fourier-pair
weights (F: dx, Finv: df), so the block does not depend on the number of
wavenumber samples M (= Nfreq) and the error converges with M.

Inputs  : sim_config.py (MFREQ_LIST, RUN_CASES, MESH_PATH),
          Cr_<case>_M<M>.npy for every M in MFREQ_LIST (from cr_builder_v2.py),
          ref_<case>.npy (from reference_solver_v2.py)
Outputs : results/fem_sweep_fixed.csv  (M, eps_L2 complex / amplitude per case)
Run     : python fem_solver_v2_sweep_fixed.py

Cost: setup_fem_system() (mesh read, K/M/C assembly) runs once and takes a few
minutes; each _run_case takes several hundred seconds per case, so a long
MFREQ_LIST is expensive.  The CSV is rewritten after every M, so partial
results survive an interrupted run.
"""

import os
import csv
import time
import pathlib

import numpy as np

import sim_config as cfg
from fem_solver_v2_single_fixed import setup_fem_system, _run_case


def _export_sweep_csv(sweep_data, save_dir, mfreq_list):
    os.makedirs(save_dir, exist_ok=True)
    fpath = os.path.join(save_dir, "fem_sweep_fixed.csv")
    with open(fpath, "w", newline="") as f:
        w = csv.writer(f)
        header = ["M"]
        for label in sweep_data:
            header += [f"{label}_eps_cx", f"{label}_eps_mag"]
        w.writerow(header)
        for mf in mfreq_list:
            row = [mf]
            for label, results in sweep_data.items():
                hit = [r for r in results if r.M_freq == mf]
                if hit and hit[0].eps_L2 is not None:
                    row += [f"{hit[0].eps_L2:.6f}", f"{hit[0].eps_L2_mag:.6f}"]
                else:
                    row += ["", ""]
            w.writerow(row)
    print(f"  [csv] sweep results saved (updated) -> {fpath}")


if __name__ == "__main__":

    run_cases   = cfg.RUN_CASES
    save_dir    = cfg.OUTPUT_DIR
    case_names  = {1: "case1", 2: "case2"}

    print(f"{'='*60}")
    print(f"  FEM M_FREQ sweep (physical normalization)")
    print(f"  MFREQ_LIST = {cfg.MFREQ_LIST}")
    print(f"{'='*60}")

    # -- Shared preprocessing (mesh read, K/M/C assembly; a few minutes) --
    print("\n[setup] reading mesh and assembling K/M/C (a few minutes)...")
    t_setup = time.perf_counter()
    fem = setup_fem_system()
    points, triangles        = fem["points"], fem["triangles"]
    K_csr, M_csr, C_base_csr = fem["K_csr"], fem["M_csr"], fem["C_base_csr"]
    N_block, C_offset        = fem["N_block"], fem["C_offset"]
    bnd_x_refl               = fem["bnd_x_refl"]
    print(f"[setup] done ({time.perf_counter()-t_setup:.1f} s),  N_block={N_block}")

    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y

    sweep_data = {case_names[c]: [] for c in run_cases}

    # M is the outer loop so the CSV can be updated after each M
    for mf in cfg.MFREQ_LIST:
        for case_id in run_cases:
            label = case_names[case_id]
            path = cfg.cr_path(label, mf)
            if not pathlib.Path(path).exists():
                print(f"  [skip] {path} not found (generate it with cr_builder_v2.py)")
                continue
            Cr = np.load(path).astype(np.complex128)
            print(f"  {label}  M={mf:3d} ...", end=" ", flush=True)
            t0 = time.perf_counter()
            res = _run_case(label, Cr,
                            points, triangles,
                            K_csr, M_csr, C_base_csr,
                            N_block, C_offset,
                            obs_xx, obs_yy,
                            bnd_x_refl=bnd_x_refl)
            sweep_data[label].append(res)
            eps_str = (f"eps(cx)={res.eps_L2:.4f}, eps(mag)={res.eps_L2_mag:.4f}"
                       if res.eps_L2 is not None else "no reference")
            print(f"done ({time.perf_counter()-t0:.1f} s,  {eps_str})")
        # Update the CSV after each M (partial results survive an interruption)
        _export_sweep_csv(sweep_data, save_dir, cfg.MFREQ_LIST)

    # -- Result table (complex eps) --
    print(f"\n{'-'*60}")
    print(f"  M_FREQ sweep results eps_L2 (complex)  (N_block = {N_block})")
    print(f"{'-'*60}")
    header = f"  {'M':>5}"
    for lbl in sweep_data:
        header += f"  {lbl:>14}"
    print(header)
    for mf in cfg.MFREQ_LIST:
        row = f"  {mf:>5}"
        for lbl in sweep_data:
            hit = [r for r in sweep_data[lbl] if r.M_freq == mf]
            eps = hit[0].eps_L2 if hit else None
            row += (f"  {eps:>14.4f}" if eps is not None else f"  {'N/A':>14}")
        print(row)

    # -- Result table (amplitude eps) --
    print(f"\n{'-'*60}")
    print(f"  M_FREQ sweep results eps_L2 (amplitude)  (N_block = {N_block})")
    print(f"{'-'*60}")
    print(header)
    for mf in cfg.MFREQ_LIST:
        row = f"  {mf:>5}"
        for lbl in sweep_data:
            hit = [r for r in sweep_data[lbl] if r.M_freq == mf]
            eps = hit[0].eps_L2_mag if hit else None
            row += (f"  {eps:>14.4f}" if eps is not None else f"  {'N/A':>14}")
        print(row)

    print("\n[done]")
