# -*- coding: utf-8 -*-
"""
bem_solver_v2_sweep_fixed.py
============================
M_FREQ sweep of the BEM solver (physical B_hat normalization).

_build_Bhat from bem_solver_v2_single_fixed.py uses the continuous
Fourier-pair weights (forward: dx, inverse: dk/2pi), so B_hat does not depend
on M and the error converges with M.

Inputs  : sim_config.py (MFREQ_LIST, NB_FIXED, RUN_CASES),
          Cr_<case>_M<M>.npy for every M in MFREQ_LIST (from cr_builder_v2.py),
          ref_<case>.npy (from reference_solver_v2.py)
Outputs : results/bem_sweep_fixed.csv  (M, eps_L2 complex / amplitude per case)
          and a convergence table on the console
Run     : python bem_solver_v2_sweep_fixed.py
"""

import os
import csv
import pathlib

import numpy as np

import sim_config as cfg
from bem_solver_v2_single_fixed import _run_case


def _export_sweep_csv(sweep_data, save_dir, mfreq_list):
    os.makedirs(save_dir, exist_ok=True)
    fpath = os.path.join(save_dir, "bem_sweep_fixed.csv")
    with open(fpath, "w", newline="") as f:
        w = csv.writer(f)
        # Header: M, <case>_eps_cx, <case>_eps_mag, ...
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
    print(f"  [csv] sweep results saved -> {fpath}")


if __name__ == "__main__":

    run_cases      = cfg.RUN_CASES
    Nb             = cfg.NB_FIXED
    save_dir       = cfg.OUTPUT_DIR
    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y
    case_names     = {1: "case1", 2: "case2"}

    print(f"{'='*60}")
    print(f"  BEM M_FREQ sweep (physical B_hat normalization)")
    print(f"  MFREQ_LIST = {cfg.MFREQ_LIST}  (Nb = {Nb} fixed)")
    print(f"  system: A = 0.5*I + H + G @ B_hat")
    print(f"{'='*60}")

    sweep_data = {}
    for case_id in run_cases:
        label = case_names[case_id]
        sweep_data[label] = []
        for mf in cfg.MFREQ_LIST:
            path = cfg.cr_path(label, mf)
            if not pathlib.Path(path).exists():
                print(f"  [skip] {path} not found (generate it with cr_builder_v2.py)")
                continue
            Cr = np.load(path).astype(complex)
            print(f"  {label}  M={mf:3d} ...", end=" ", flush=True)
            res = _run_case(label, Cr, Nb, obs_xx, obs_yy)
            sweep_data[label].append(res)
            eps_str = (f"eps(cx)={res.eps_L2:.4f}, eps(mag)={res.eps_L2_mag:.4f}"
                       if res.eps_L2 is not None else "no reference")
            print(f"done ({res.elapsed_s:.1f} s,  {eps_str})")

    # -- Result table (complex eps) --
    print(f"\n{'-'*60}")
    print(f"  M_FREQ sweep results eps_L2 (complex)  (Nb = {Nb} fixed)")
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
    print(f"  M_FREQ sweep results eps_L2 (amplitude)  (Nb = {Nb} fixed)")
    print(f"{'-'*60}")
    print(header)
    for mf in cfg.MFREQ_LIST:
        row = f"  {mf:>5}"
        for lbl in sweep_data:
            hit = [r for r in sweep_data[lbl] if r.M_freq == mf]
            eps = hit[0].eps_L2_mag if hit else None
            row += (f"  {eps:>14.4f}" if eps is not None else f"  {'N/A':>14}")
        print(row)

    _export_sweep_csv(sweep_data, save_dir, cfg.MFREQ_LIST)
    print("\n[done]")
