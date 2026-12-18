# -*- coding: utf-8 -*-
"""
run_fem_reference.py
====================
表 V（計算コスト）の有限要素法の誤差を、境界要素法と同じ基準にそろえるための計算。
  境界要素法の誤差 : 溝を 2.5 mm の要素でメッシュで表した解に対する値（../bem_cost）
  有限要素法の誤差 : これまでは、同じ 5 mm の格子で溝をメッシュで表した解に対する値（sec4G_table3_case3 の run_fem_groove.py）
ここでは、有限要素法でも溝を 2.5 mm の要素でメッシュで表した解（約 433 万節点）を作り、
5 mm の 2 つのモデル（溝をメッシュで表す／作用素、台 3k）の誤差を、その解に対して求める。

計算するもの / what is computed
  1) 溝をメッシュで表した有限要素法の解、要素寸法 2.5 mm（Case 3、1500 Hz、構造格子、SciPy の直接法、MMD_AT_PLUS_A）
  2) sec4G_table3_case3/fem_groove_fields_h0.005.npz にある 5 mm の音場（geometry, ext3k, prop, rigid）との相対 L2 誤差
     観測点と誤差の定義は sec4G_table3_case3/run_fem_groove.py と同じ（81 x 88 点、音源から 0.05 m 以内を除く）

実行 / usage（Windows のコマンドプロンプト、このファイルのあるフォルダで）
  python run_fem_reference.py            （参照解の要素寸法 0.0025 m。目安: 15〜30 分、最大メモリ 約 20 GB）
  python run_fem_reference.py 0.01       （動作確認用。数十秒）
出力 / output
  field_geometry_h<要素寸法>.npy   参照解の観測点での音圧
  fem_reference_errors.csv          誤差と計算の記録（追記）
  fem_reference_errors.png          誤差の棒グラフと、差の分布
  environment_<要素寸法>.txt        計算機の情報
"""
import os, sys, time, platform
import numpy as np
from scipy.sparse.linalg import splu

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (os.path.join("..", "common"), "fem_cost_measurement"):
    sys.path.insert(0, os.path.join(HERE, "..", d))
import run_cost_measurement as rcm          # groove_fem（溝をメッシュで表す系）、sample_full、peak_memory_gb

# 観測点（sec4G_table3_case3/run_fem_groove.py と同じ） / observation points
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy)
mask = (np.hypot(XX.ravel(), YY.ravel()) > 0.05)      # 音源のごく近くを除く


def rel(a, b):
    """相対 L2 誤差 [%]（b が基準）"""
    return float(np.linalg.norm((a - b)[mask]) / np.linalg.norm(b[mask]) * 100)


def main():
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0025
    tag = f"{h:g}"
    try:
        import psutil
        avail = psutil.virtual_memory().available / 1e9
        print(f"available memory: {avail:.1f} GB", flush=True)
        if h < 0.003 and avail < 22:
            print("注意: 空きメモリが 22 GB 未満です。ほかのアプリを閉じてから実行してください。"
                  "（このまま続けます。メモリ不足なら途中で止まります）", flush=True)
    except ImportError:
        pass

    # --- 1) 溝をメッシュで表した参照解 ---
    t0 = time.perf_counter(); A, b, info = rcm.groove_fem(h); ta = time.perf_counter() - t0
    n, nnz = A.shape[0], A.nnz
    print(f"assembled: nodes = {n}, nnz = {nnz}, {ta:.1f} s", flush=True)
    t0 = time.perf_counter(); lu = splu(A, permc_spec="MMD_AT_PLUS_A"); tf = time.perf_counter() - t0
    lu_nnz = int(lu.L.nnz + lu.U.nnz)
    print(f"factorized: nnz(L+U) = {lu_nnz}, {tf:.1f} s", flush=True)
    t0 = time.perf_counter(); p = lu.solve(b); ts = time.perf_counter() - t0
    ref = rcm.sample_full(info, p, ox, oy, np)
    del lu, A
    peak = rcm.peak_memory_gb()
    np.save(os.path.join(HERE, f"field_geometry_h{tag}.npy"), ref)
    print(f"solved: {ts:.1f} s, peak memory = {peak:.2f} GB", flush=True)

    # --- 2) 5 mm の音場との誤差 ---
    d5 = np.load(os.path.join(HERE, "..", "..", "sec4G_table3_case3", "fem_groove_fields_h0.005.npz"))
    names = [("geometry", "FEM, grooves meshed, 5 mm"), ("ext3k", "FEM, operator (3k), 5 mm"),
             ("prop", "FEM, operator (k), 5 mm"), ("rigid", "FEM, flat rigid, 5 mm")]
    err = {k: rel(d5[k], ref) for k, _ in names}
    same = rel(d5["ext3k"], d5["geometry"])          # これまでの定義（同じ 5 mm の格子の解が基準）: 1.39 になるはず

    out = os.path.join(HERE, "fem_reference_errors.csv")
    if not os.path.exists(out):
        open(out, "w", encoding="utf-8").write(
            "h_ref_m,nodes,lu_nnz,assemble_s,factor_s,solve_s,peak_memory_GB,"
            "err_geometry5_percent,err_ext3k5_percent,err_prop5_percent,err_rigid5_percent,err_ext3k5_vs_geometry5_percent\n")
    open(out, "a", encoding="utf-8").write(
        f"{h},{n},{lu_nnz},{ta:.1f},{tf:.1f},{ts:.1f},{peak:.2f},"
        f"{err['geometry']:.3f},{err['ext3k']:.3f},{err['prop']:.3f},{err['rigid']:.3f},{same:.3f}\n")
    print(f"\n=== 5 mm の有限要素法の誤差（基準: 溝を {h*1000:g} mm でメッシュで表した有限要素法の解）===")
    for k, lab in names:
        print(f"  {lab:32s} {err[k]:7.3f} %")
    print(f"  （参考）作用素 3k と 溝メッシュ、どちらも 5 mm どうし: {same:.3f} %（これまでの表 V の値 1.4）", flush=True)

    open(os.path.join(HERE, f"environment_{tag}.txt"), "w", encoding="utf-8").write(
        f"date: {time.strftime('%Y-%m-%d %H:%M')}\nplatform: {platform.platform()}\nprocessor: {platform.processor()}\n"
        f"logical CPUs: {os.cpu_count()}\npython: {platform.python_version()}\nnumpy: {np.__version__}\n")

    # --- 図: 誤差の棒グラフと差の分布 ---
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    v = [err[k] for k, _ in names]
    ax[0].bar(range(4), v, color="0.4"); ax[0].set_yscale("log")
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["grooves\nmeshed", "operator\n(3k)", "operator\n(k)", "flat\nrigid"])
    for i, y in enumerate(v):
        ax[0].text(i, y, f"{y:.2f}", ha="center", va="bottom")
    ax[0].set_ylabel("relative $L^2$ error (%)"); ax[0].set_title(f"5-mm FEM models vs FEM, grooves meshed, {h*1000:g} mm", fontsize=9)
    sc = np.abs(ref[mask]).max()
    for a, k, lab in [(ax[1], "geometry", "grooves meshed, 5 mm"), (ax[2], "ext3k", "operator (3k), 5 mm")]:
        d = (np.abs(d5[k] - ref) / sc * 100).reshape(len(oy), len(ox))
        im = a.pcolormesh(ox, oy, d, shading="auto", cmap="viridis", vmin=0, vmax=np.percentile(d, 99))
        a.set_aspect("equal"); a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
        a.set_title(f"|difference| (% of max |p|): {lab}", fontsize=9); fig.colorbar(im, ax=a)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fem_reference_errors.png"), dpi=150); plt.close(fig)
    print("finished: " + out)


if __name__ == "__main__":
    main()
