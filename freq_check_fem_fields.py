# -*- coding: utf-8 -*-
"""
freq_check_fem_fields.py — FEM frequency-variation check, field-saving variant
====================================================================
Same computation as freq_check_fem.py (physical scale of the paper:
L=4 m, T=0.2 m, a=0.5, M=200, same mesh and PML settings; only the
frequency changes), but additionally stores p_obs and p_ref for both cases
in fields/.

Run (from the code directory):
    python3 freq_check_fem_fields.py 1500 2 2    # baseline (should reproduce ~6.0 / 6.2 %)
    python3 freq_check_fem_fields.py 500  2 2    # low-frequency side
    python3 freq_check_fem_fields.py 3000 4 4    # high-frequency side (mesh limit, MM truncation +-4)

Arguments: <freq_Hz> <MM truncation M> <MM truncation N>

Notes:
  - Existing ref_case*.npy / results/ files are never overwritten: the
    reference is generated in memory and fem._load_reference is replaced.
  - The PML stretching depends on cfg.K, so the FEM system is reassembled
    for every frequency (setup_fem_system is re-run).
  - At 3000 Hz diffraction orders up to +-3 propagate, so raise the MM
    truncation to +-4.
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
    f    = float(sys.argv[1])
    Mord = int(sys.argv[2])
    Nord = int(sys.argv[3])
    set_freq(f)

    # Import after the frequency is set
    import reference_solver_v2 as ref
    import cr_builder_v2 as crb
    import fem_solver_v2_single_fixed as fem

    k, lam = cfg.K, cfg.LAM
    M      = 200
    T, a   = 0.20, 0.50

    print(f"=== FEM  f={f:.0f} Hz  k={k:.2f}  lam={lam:.4f} m  "
          f"2L/lam={2*cfg.REFLECTOR_LENGTH/lam:.1f}  T/lam={T/lam:.2f}  "
          f"MM orders M=N={Mord} ===", flush=True)

    # --- reference solutions (generated in memory, no files written) ---
    XX, YY = np.meshgrid(cfg.OBS_X, cfg.OBS_Y)
    t0 = time.perf_counter()
    p1_ref = ref.compute_field_rigid(XX, YY, 0.0, 0.0, k, cfg.Y_BC)
    p2_ref = ref.compute_field_slit(XX, YY, 0.0, 0.0, k, lam, cfg.Y_BC,
                                    T=T, a=a, M=Mord, N=Nord,
                                    N_kx_synth=500, N_x_bnd=801)
    refs = {"case1": p1_ref, "case2": p2_ref}
    print(f"  reference done ({time.perf_counter()-t0:.1f} s)", flush=True)

    # Replace _load_reference so that the existing ref_case*.npy are untouched
    fem._load_reference = lambda label, shape: (
        refs[label] if refs[label].shape == shape else None)

    # --- Cr matrices ---
    Cr1 = np.eye(M, dtype=complex)
    Cr2 = crb.build_Cr_case2(k, lam, M, T, a, Mord, Nord)

    # --- FEM assembly (rebuilt per frequency because the PML depends on K) ---
    t0  = time.perf_counter()
    sy  = fem.setup_fem_system()
    print(f"  FEM assembly done ({time.perf_counter()-t0:.1f} s)", flush=True)

    # --- run both cases and save the fields to fields/ ---
    import os
    os.makedirs("fields", exist_ok=True)
    tag = f"{int(f):04d}"
    for label, Cr in [("case1", Cr1), ("case2", Cr2)]:
        res = fem._run_case(label, Cr,
                            sy["points"], sy["triangles"],
                            sy["K_csr"], sy["M_csr"], sy["C_base_csr"],
                            sy["N_block"], sy["C_offset"],
                            cfg.OBS_X, cfg.OBS_Y,
                            bnd_x_refl=sy["bnd_x_refl"])
        np.save(f"fields/fem_{label}_f{tag}_pobs.npy", res.p_obs)
        np.save(f"fields/fem_{label}_f{tag}_pref.npy", refs[label])
        eps = res.eps_L2
        print(f"  {label}: eps_L2 = {eps*100:.2f}%  "
              f"({res.elapsed_s:.1f} s)" if eps is not None
              else f"  {label}: reference shape mismatch", flush=True)

    print("[done]", flush=True)


if __name__ == "__main__":
    main()
