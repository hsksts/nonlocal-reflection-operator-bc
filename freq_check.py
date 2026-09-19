# -*- coding: utf-8 -*-
"""
Frequency-variation check for the BEM + Cr pipeline
=================================================
Keeps the physical scale of the paper (L=4 m, T=0.2 m, a=0.5, Nb=120, M=200)
and changes only the frequency, to see how the error of the proposed
nonlocal BC behaves away from the baseline 1500 Hz.

- 500 Hz  : low-frequency side. T/lambda ~ 0.29, so all diffraction orders
            are evanescent (C_r is essentially specular). BEM resolution
            ~17 elements per wavelength.
- 3000 Hz : high-frequency side (mesh limit, ~3.4 elements per wavelength).
            T/lambda ~ 1.75, so more diffraction orders propagate; the
            mode-matching truncation is raised to M=N=4.

The reference solution uses the same implementation as reference_solver_v2
(image source / mode matching + angular-spectrum synthesis).
Run:  python3 freq_check.py <freq_Hz> <M_order> <N_order>
"""
import sys
import time
import numpy as np

import sim_config as cfg


def set_freq(f: float) -> None:
    """Update all frequency-dependent constants of sim_config at once."""
    cfg.FREQ  = f
    cfg.OMEGA = 2.0 * np.pi * f
    cfg.K     = cfg.OMEGA / cfg.C
    cfg.LAM   = cfg.C / f


def main() -> None:
    f     = float(sys.argv[1])
    Mord  = int(sys.argv[2])
    Nord  = int(sys.argv[3])
    set_freq(f)

    # Import after the frequency is set (these modules read cfg.K/LAM at call
    # time, so no re-evaluation of module constants is needed).
    import reference_solver_v2 as ref
    import cr_builder_v2 as crb
    import bem_solver_v2_single_fixed as bem

    k, lam = cfg.K, cfg.LAM
    Nb, M  = cfg.NB_FIXED, 200
    T, a   = 0.20, 0.50
    twoL_lam = 2.0 * cfg.REFLECTOR_LENGTH / lam

    print(f"=== f={f:.0f} Hz  k={k:.2f}  lam={lam:.4f} m  "
          f"2L/lam={twoL_lam:.1f}  elems/lam={(lam/(4.0/Nb)):.2f}  "
          f"T/lam={T/lam:.2f}  MM orders M=N={Mord} ===", flush=True)

    XX, YY = np.meshgrid(cfg.OBS_X, cfg.OBS_Y)
    obs_pts = np.column_stack([XX.ravel(), YY.ravel()])

    # --- reference solutions ---
    t0 = time.perf_counter()
    p1_ref = ref.compute_field_rigid(XX, YY, 0.0, 0.0, k, cfg.Y_BC)
    p2_ref = ref.compute_field_slit(XX, YY, 0.0, 0.0, k, lam, cfg.Y_BC,
                                    T=T, a=a, M=Mord, N=Nord,
                                    N_kx_synth=500, N_x_bnd=801)
    print(f"  reference done ({time.perf_counter()-t0:.1f} s)", flush=True)

    # --- Cr matrices ---
    Cr1 = np.eye(M, dtype=complex)
    Cr2 = crb.build_Cr_case2(k, lam, M, T, a, Mord, Nord)
    n_offdiag = int((np.abs(Cr2 - np.diag(np.diag(Cr2))) > 1e-10).sum())
    print(f"  Cr2: {n_offdiag} nonzero off-diagonal entries", flush=True)

    # --- BEM run (both cases) ---
    x_l = -cfg.REFLECTOR_LENGTH / 2.0
    x_r =  cfg.REFLECTOR_LENGTH / 2.0
    elems  = bem._build_elements(x_l, x_r, cfg.Y_BC, Nb)
    mids_x = np.array([el["mid"][0] for el in elems])

    for label, Cr, p_ref in [("Case1", Cr1, p1_ref), ("Case2", Cr2, p2_ref)]:
        t0 = time.perf_counter()
        B      = bem._build_B(Cr, k, lam)
        B_hat  = bem._build_Bhat(B, mids_x, lam)
        p_bnd, _, _ = bem._solve_bem(elems, B_hat, cfg.SOURCE_POS, k)
        p_flat = bem._compute_field(elems, p_bnd, B_hat, cfg.SOURCE_POS,
                                    obs_pts, k)
        r = p_ref.ravel()
        eps = np.linalg.norm(p_flat - r) / np.linalg.norm(r)
        print(f"  {label}: eps_L2 = {eps*100:.2f}%  "
              f"({time.perf_counter()-t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
