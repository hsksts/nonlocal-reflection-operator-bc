# -*- coding: utf-8 -*-
"""
run_setting_check.py
====================
表 II（16 m の行）と表 III（Case 2）の設定の違いを切り分け、表 III と音源高さの検討を
表 II と同じ設定（要素数 480、k_max = k は主ベンチマークの作用素）で計算し直す。

境界要素法、Case 2（周期スリット）、1500 Hz、反射体の長さ 16 m。参照解は無限・減衰成分あり（次数 8）。
  (1) 伝搬成分のみの作用素の 2 つの作り方 × 要素数 480, 960
        table2_grid: [-k, k] の一様格子（両端が ±k）、M = 800（paper_setup.cr_case2。表 II、図 5、図 6 と同じ）
        table3_grid: 刻み 2k/800 の格子、台は 0.999k で打ち切り（case2_ext.build_B。以前の表 III）
      と、台を広げた作用素（k_max/k = 1.2, 1.5, 2, 3）× 要素数 480, 960
  (2) 音源高さ 1.5〜0.05 m：主ベンチマークの作用素、台 3k の作用素、Case 1（剛）× 要素数 480, 960
      （音源から 0.1 m 以内の観測点は除く）

出力: table2_table3_setting_check.csv, source_height_setting_check.csv
実行 / run:  python run_setting_check.py        （所要時間: 15〜20 分程度）
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common")); sys.path.insert(0, HERE)
import paper_setup as ps            # noqa: E402
import case2_ext as cx              # noqa: E402
import groove_bem_compare as gc     # noqa: E402
from reference_B import ref_cont    # noqa: E402

ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
L = 16.0


def bt_extended(K, xs, dx, r, order=8):
    """台を r*k にした作用素（物理領域）。r <= 1 のときは 0.999k で打ち切る"""
    cx.NORD = order; dk = 2 * K / 800
    grid, Cr, B = cx.build_B("slit", K, r * (0.999 if r <= 1 else 1.0), dk)
    return (np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)) @ B @ (np.exp(-1j * np.outer(grid, xs)) * dx)


def main():
    q = ps.Problem(L=L); K = q.k
    # ---------------- (1) 設定の切り分け ----------------
    rB = ref_cont(q, ox, oy, True, True, nord=8)
    rows = ["operator_grid,order,kmax_over_k,Nb,error_percent"]
    for Nb in (480, 960):
        for order in (6, 8):
            ps.N_ORD = order; Cr, g = ps.cr_case2(q, 800)
            e = ps.rel(ps.solve_segment(q, Nb, Cr, g, pts), rB)
            rows.append(f"table2_grid,{order},1,{Nb},{e:.2f}"); print(rows[-1], flush=True)
        ps._set_k(q); m = ps.OpenSegment(L, Nb); xs = m.mid[:, 0]
        Gm, Hm = gc.influence(m, m.mid, self_term=True)
        for r in (1.0, 1.2, 1.5, 2.0, 3.0):
            Bt = bt_extended(K, xs, L / Nb, r)
            p = np.linalg.solve(0.5 * np.eye(Nb) + Hm - 1j * K * Gm @ Bt, gc.p_inc(m.mid))
            e = ps.rel(gc.field(m, p, Bt, pts), rB)
            rows.append(f"table3_grid,8,{r:g},{Nb},{e:.2f}"); print(rows[-1], flush=True)
    open(os.path.join(HERE, "table2_table3_setting_check.csv"), "w").write("\n".join(rows) + "\n")

    # ---------------- (2) 音源高さ ----------------
    HS = [1.5, 0.75, 0.4, 0.2, 0.1, 0.05]; refs = {}
    for hs in HS:
        pb = ps.Problem(L=L, src=(0.0, ps.Y_BC + hs)); ps._set_k(pb)
        smax = max(1.2, float(np.arcsinh(12.0 / hs / K)))
        nord = max(8, int(np.ceil((K * np.cosh(smax) + K) / (2 * np.pi / ps.T_SLIT))) + 3)
        refs[hs] = ref_cont(pb, ox, oy, True, True, s_max=smax, nord=nord)
    rows = ["Nb,source_height_m,model,error_percent"]
    for Nb in (480, 960):
        ps._set_k(q); m = ps.OpenSegment(L, Nb); xs = m.mid[:, 0]
        Gm, Hm = gc.influence(m, m.mid, self_term=True)
        ops = {}
        ps.N_ORD = 6; Cr, g = ps.cr_case2(q, 800); Bt = gc.build_Bt(Cr, g, xs)
        ops["propagating (main operator)"] = (Bt, np.linalg.inv(0.5 * np.eye(Nb) + Hm - 1j * K * Gm @ Bt))
        Bt = bt_extended(K, xs, L / Nb, 3.0)
        ops["support 3k"] = (Bt, np.linalg.inv(0.5 * np.eye(Nb) + Hm - 1j * K * Gm @ Bt))
        ops["Case 1 rigid"] = (None, np.linalg.inv(0.5 * np.eye(Nb) + Hm))
        for hs in HS:
            pb = ps.Problem(L=L, src=(0.0, ps.Y_BC + hs)); ps._set_k(pb)
            msk = np.hypot(pts[:, 0] - pb.src[0], pts[:, 1] - pb.src[1]) > 0.1
            pin = gc.p_inc(m.mid)
            for name, (Bt, Ainv) in ops.items():
                ref = ps.ref_rigid(pb, pts) if name == "Case 1 rigid" else refs[hs]
                e = ps.rel(gc.field(m, Ainv @ pin, Bt, pts), ref, msk)
                rows.append(f"{Nb},{hs},{name},{e:.2f}"); print(rows[-1], flush=True)
    open(os.path.join(HERE, "source_height_setting_check.csv"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
