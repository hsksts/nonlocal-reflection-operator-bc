# -*- coding: utf-8 -*-
"""BEM frequency-variation check, field-saving variant: same computation as
freq_check.py, but stores p_obs and p_ref for both cases in fields/.
Run:  python3 freq_check_fields.py <freq_Hz> <M_order> <N_order>"""
import sys, time
import numpy as np
import sim_config as cfg

def set_freq(f):
    cfg.FREQ = f; cfg.OMEGA = 2*np.pi*f; cfg.K = cfg.OMEGA/cfg.C; cfg.LAM = cfg.C/f

def main():
    f, Mord, Nord = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    set_freq(f)
    import reference_solver_v2 as ref
    import cr_builder_v2 as crb
    import bem_solver_v2_single_fixed as bem
    import os
    os.makedirs("fields", exist_ok=True)

    k, lam, Nb, M, T, a = cfg.K, cfg.LAM, cfg.NB_FIXED, 200, 0.20, 0.50
    XX, YY = np.meshgrid(cfg.OBS_X, cfg.OBS_Y)
    obs_pts = np.column_stack([XX.ravel(), YY.ravel()])

    p1_ref = ref.compute_field_rigid(XX, YY, 0.0, 0.0, k, cfg.Y_BC)
    p2_ref = ref.compute_field_slit(XX, YY, 0.0, 0.0, k, lam, cfg.Y_BC,
                                    T=T, a=a, M=Mord, N=Nord,
                                    N_kx_synth=500, N_x_bnd=801)
    Cr = {"case1": np.eye(M, dtype=complex),
          "case2": crb.build_Cr_case2(k, lam, M, T, a, Mord, Nord)}
    refs = {"case1": p1_ref, "case2": p2_ref}

    elems  = bem._build_elements(-2.0, 2.0, cfg.Y_BC, Nb)
    mids_x = np.array([el["mid"][0] for el in elems])
    tag = f"{int(f):04d}"
    for label in ["case1", "case2"]:
        t0 = time.perf_counter()
        B  = bem._build_B(Cr[label], k, lam)
        Bh = bem._build_Bhat(B, mids_x, lam)
        p_bnd, _, _ = bem._solve_bem(elems, Bh, cfg.SOURCE_POS, k)
        p = bem._compute_field(elems, p_bnd, Bh, cfg.SOURCE_POS, obs_pts, k).reshape(XX.shape)
        r = refs[label]
        eps = np.linalg.norm(p - r) / np.linalg.norm(r)
        np.save(f"fields/bem_{label}_f{tag}_pobs.npy", p)
        np.save(f"fields/bem_{label}_f{tag}_pref.npy", r)
        print(f"  {label}: eps={eps*100:.2f}%  ({time.perf_counter()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
