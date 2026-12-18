# -*- coding: utf-8 -*-
"""
run_table_fill_bem.py
=====================
改訂稿の「モデルの比較」の表で、値のなかった欄を境界要素法で埋める（2026-12-08）。

(1) Case 2（周期スリット）、反射体 4 m、1500 Hz、台を 3k に広げた作用素
    設定は表 II の 4 m の行と同じ: 要素数 120（一定要素）、bin の間隔 2k/200、参照解は無限の面（次数 8、エバネッセント成分あり）。
    照合のため、局所反応モデルと伝搬成分のみの作用素（次数 6）も同じ計算で求める（原稿の値は 6.8% と 6.8%）。
    比較のため Case 1（平らな剛な面、鏡像の参照解）も求める（原稿の値は 2.6%）。
(2) Case 3（周期溝）の設定で、平らな剛なスラブを作用素のモデルと同じメッシュ（10 mm、820 要素）で解いた解を、
    同じスラブを細かいメッシュ（2.5 mm）で解いた解と比べる。
    参照解と同じ有限の反射体なので端の寄与は入らず、メッシュだけによる差を表す。

出力 / outputs: table_fill_bem.csv
実行 / run: python run_table_fill_bem.py   （Claude の環境で数分）
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REV = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(REV, "common")); sys.path.insert(0, os.path.join(REV, "sec4E_table2_reflector_length", "bem_reflector_length"))
import paper_setup as ps            # noqa: E402
import case2_ext as cx              # noqa: E402
import groove_bem_compare as gc     # noqa: E402

rows = ["item,model,relative_L2_error_percent,note"]


def add(item, model, e, note=""):
    rows.append("%s,%s,%.2f,%s" % (item, model, e, note)); print(rows[-1], flush=True)


def bt_extended(K, xs, dx, r, dk, order=8):
    """台を r*k にした作用素（物理領域、Z0 を掛けた形）。figures/fig8_bem_fields_order8 と同じ作り方で、bin の間隔 dk だけを引数にした"""
    cx.NORD = order
    grid, Cr, B = cx.build_B("slit", K, r * (0.999 if r <= 1 else 1.0), dk)
    return (np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)) @ B @ (np.exp(-1j * np.outer(grid, xs)) * dx)


def case2_L4():
    from reference_B import ref_cont
    L, NB, M = 4.0, 120, 200
    ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)          # 表 II と同じ観測格子
    pts = np.c_[[a.ravel() for a in np.meshgrid(ox, oy)]].T
    q = ps.Problem(L=L); K = q.k; ps._set_k(q)
    ref = ref_cont(q, ox, oy, True, True, nord=8).ravel()
    m = ps.OpenSegment(L, NB); xs = m.mid[:, 0]
    Gm, Hm = gc.influence(m, m.mid, self_term=True)
    A0 = 0.5 * np.eye(NB) + Hm; pin = gc.p_inc(m.mid)
    # Case 1（剛な面）: 鏡像の参照解
    p = np.linalg.solve(A0, pin)
    add("case2_L4_bem", "rigid_case1", ps.rel(gc.field(m, p, np.zeros((NB, NB), complex), pts), ps.ref_rigid(q, pts)), "Case 1 against the image source")
    ops = {}
    ops["local"] = np.diag(np.where(np.mod(xs, ps.T_SLIT) < ps.A_SLIT * ps.T_SLIT - 1e-9, 1.0, 0.0)).astype(complex)
    ps.N_ORD = 6; Cr, g = ps.cr_case2(q, M); ops["propagating"] = gc.build_Bt(Cr, g, xs)
    for r in (1.2, 1.5, 2.0, 3.0):
        ops["support_%gk" % r] = bt_extended(K, xs, L / NB, r, 2 * K / M)
    for name, Bt in ops.items():
        p = np.linalg.solve(A0 - 1j * K * Gm @ Bt, pin)
        add("case2_L4_bem", name, ps.rel(gc.field(m, p, Bt, pts), ref), "Nb=120; dk=2k/200")


def case3_rigid_slab():
    XX, YY = np.meshgrid(gc.OBS_X, gc.OBS_Y); pts = np.c_[XX.ravel(), YY.ravel()]
    res = {}
    for h in (0.01, 0.005, 0.0025):
        mB = gc.Mesh(gc.slab_vertices(False), h)
        p, Bf = gc.solve(mB, None)
        res[h] = gc.field(mB, p, Bf, pts); print("flat rigid slab h=%g elements=%d" % (h, mB.n), flush=True)
    add("case3_flat_rigid_slab_bem", "h=10mm_vs_2.5mm", 100 * gc.rel(res[0.01], res[0.0025]), "mesh-only difference; same finite slab")
    add("case3_flat_rigid_slab_bem", "h=5mm_vs_2.5mm", 100 * gc.rel(res[0.005], res[0.0025]), "mesh-only difference; same finite slab")


if __name__ == "__main__":
    case2_L4()
    open(os.path.join(HERE, "table_fill_bem.csv"), "w").write("\n".join(rows) + "\n")
    case3_rigid_slab()
    open(os.path.join(HERE, "table_fill_bem.csv"), "w").write("\n".join(rows) + "\n")
