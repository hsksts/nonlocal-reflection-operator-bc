# -*- coding: utf-8 -*-
"""
run_ordering_cost.py
====================
有限要素法の計算コスト（解析 1 回の時間・最大メモリ）を、疎行列の直接法（SciPy の SuperLU）の並べ替えを
対称な構造の行列に合うもの（permc_spec="MMD_AT_PLUS_A"）にして測り直す。
これまでの計測（32〜35）は既定の並べ替え（COLAMD）で、分解が 4〜5 倍遅く、モデル間の大小も並べ替えに左右されていた。

計測するモデル（各モデル・各回を別プロセスで計算し、最大メモリが混ざらないようにする）:
  geo_a      : (a) 周期溝（剛）を形状どおりにメッシュ化
  geo_c      : (c) 2 cm 多孔質層＋空気の溝を形状どおりにメッシュ化
  flat_rigid : 平らな剛面（参考）
  dense_a    : 平らな面＋非局所項の密ブロック（台 3k）、(a) の C_r     … 原稿の実装
  dense_c    : 平らな面＋非局所項の密ブロック（台 3k）、(c) の C_r     … 原稿の実装
記録: 節点数、分解後の非零成分（L + U）、組み立て・分解・求解の時間、最大メモリ、構造を切ったメッシュとの相対 L2 誤差

実行 / usage（Windows のコマンドプロンプト、このファイルのあるフォルダで）:
  python run_ordering_cost.py                         （要素寸法 0.01 m と 0.005 m、MMD_AT_PLUS_A、各 2 回）
  python run_ordering_cost.py 0.005                   （要素寸法を指定）
  python run_ordering_cost.py 0.005 --reps 3 --orderings MMD_AT_PLUS_A,COLAMD
出力: ordering_cost.csv（1 行 1 計算、追記）、ordering_cost.png、environment.txt
所要時間の目安: 0.01 m で 2 分、0.005 m で 20〜30 分（MMD_AT_PLUS_A、各 2 回）。
"""
import os, sys, time, json, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (os.path.join("..", "common"), "fem_cost_measurement", os.path.join("..", "34_porous_groove"), os.path.join("..", "35_layer_groove")):
    sys.path.insert(0, os.path.join(HERE, "..", d))
OUT_CSV = os.path.join(HERE, "ordering_cost.csv")
MODELS = ["geo_a", "geo_c", "flat_rigid", "dense_a", "dense_c"]   # 参照（geo_*）を先に計算する
COLUMNS = ["model", "ordering", "h_m", "repeat", "unknowns", "lu_nnz", "assemble_s", "factor_s", "solve_s", "total_s",
           "peak_memory_GB", "error_vs_geometry_percent", "note"]


def worker(model, ordering, h):
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    import porous_common as pc
    import layer_common as lc
    import evanescent_extension_test as ev
    from fem_structured import FemModel
    import run_cost_measurement as rcm
    K = pc.K
    ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
    surf = model[-1]                                   # "a" または "c"
    ref_file = os.path.join(HERE, f"field_geo_{surf}_h{h:g}.npy")
    note, err = "", float("nan")
    t0 = time.perf_counter()
    if model == "geo_a":
        A, b, info = rcm.groove_fem(h)
    elif model == "geo_c":
        A, b, info = lc.Layer(0.02, "air").geometry_system(h)
    else:
        fm = FemModel(h); A = fm.base_matrix(); b = fm.rhs()
        if model.startswith("dense"):
            # 非局所項 -i k S_b F^-1 B F を、反射体の節点どうしの密ブロックとして系行列に足す（原稿の実装）
            r = fm.refl; xs = fm.x[r]; dx = (xs[-1] - xs[0]) / (len(xs) - 1)
            dk0 = (2 * np.pi / pc.L) / 8
            if surf == "a":
                grid, _, B = ev.build_ext(3.0 * K, dk0)
            else:
                grid, _, B = lc.Layer(0.02, "air").build_ext(3.0 * K, dk0)
            dk = grid[1] - grid[0]
            F = np.exp(-1j * np.outer(grid, xs)) * dx
            UB = -1j * fm.k * (fm.Sb[np.ix_(r, r)] @ (np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi))) @ B
            rr, cc = np.meshgrid(r, r, indexing="ij")
            A = (A + sp.csc_matrix(((UB @ F).ravel(), (rr.ravel(), cc.ravel())), shape=A.shape)).tocsc()
            del UB, F, rr, cc
            note = f"M={len(grid)}; dense block {len(r)}x{len(r)}"
    ta = time.perf_counter() - t0
    t0 = time.perf_counter(); lu = splu(A, permc_spec=ordering); tf = time.perf_counter() - t0
    t0 = time.perf_counter(); p = lu.solve(b); ts = time.perf_counter() - t0
    if model.startswith("geo"):
        f = pc.sample_full(info, p, ox, oy); np.save(ref_file, f)
    elif model.startswith("dense"):
        f = fm.sample(p, ox, oy)
        if os.path.exists(ref_file):
            ref = np.load(ref_file); err = float(np.linalg.norm(f - ref) / np.linalg.norm(ref) * 100)
    res = dict(model=model, ordering=ordering, h_m=h, unknowns=A.shape[0], lu_nnz=int(lu.L.nnz + lu.U.nnz),
               assemble_s=ta, factor_s=tf, solve_s=ts, total_s=ta + tf + ts,
               peak_memory_GB=rcm.peak_memory_gb(), error_vs_geometry_percent=err, note=note)
    print("RESULT " + json.dumps(res), flush=True)


def fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def run_one(model, ordering, h, rep):
    print(f"--- {model}  {ordering}  h = {h} m  (run {rep})", flush=True)
    pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", model, ordering, str(h)],
                        capture_output=True, text=True)
    for line in pr.stdout.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:]); res["repeat"] = rep
            row = ",".join(fmt(res.get(c, "")) for c in COLUMNS)
            open(OUT_CSV, "a", encoding="utf-8").write(row + "\n"); print("    " + row, flush=True)
            return
    print(pr.stdout[-2000:], pr.stderr[-3000:])
    open(OUT_CSV, "a", encoding="utf-8").write(f"{model},{ordering},{h},{rep},failed\n")


def plot():
    """要素寸法ごと・並べ替えごとに、モデル別の合計時間（各回の最小値）と最大メモリを棒グラフにする"""
    import csv
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")) if r.get("total_s") not in (None, "", "failed")]
    if not rows:
        return
    keys = sorted({(float(r["h_m"]), r["ordering"]) for r in rows})
    fig, ax = plt.subplots(2, len(keys), figsize=(4.2 * len(keys), 7), squeeze=False)
    for j, (h, o) in enumerate(keys):
        sub = [r for r in rows if float(r["h_m"]) == h and r["ordering"] == o]
        tmin = [min([float(r["total_s"]) for r in sub if r["model"] == m] or [0]) for m in MODELS]
        mem = [max([float(r["peak_memory_GB"]) for r in sub if r["model"] == m] or [0]) for m in MODELS]
        for a, v, t in [(ax[0, j], tmin, "time of a single analysis (s), min over runs"), (ax[1, j], mem, "peak memory (GB)")]:
            a.bar(range(len(MODELS)), v); a.set_xticks(range(len(MODELS))); a.set_xticklabels(MODELS, rotation=30, fontsize=7)
            for x, y in enumerate(v):
                a.text(x, y, f"{y:.3g}", ha="center", va="bottom", fontsize=7)
            a.set_title(f"h = {h*1000:g} mm, {o}\n{t}", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "ordering_cost.png"), dpi=150)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], float(sys.argv[4])); sys.exit(0)
    args = sys.argv[1:]; reps, orderings, hs = 2, ["MMD_AT_PLUS_A"], []
    i = 0
    while i < len(args):
        if args[i] == "--reps":
            reps = int(args[i + 1]); i += 2
        elif args[i] == "--orderings":
            orderings = args[i + 1].split(","); i += 2
        else:
            hs.append(float(args[i])); i += 1
    hs = hs or [0.01, 0.005]
    import run_cost_measurement as rcm
    rcm.HERE = HERE; rcm.write_environment()
    if not os.path.exists(OUT_CSV):
        open(OUT_CSV, "w", encoding="utf-8").write(",".join(COLUMNS) + "\n")
    for h in hs:
        for o in orderings:
            for rep in range(1, reps + 1):
                for m in MODELS:
                    run_one(m, o, h, rep)
    plot()
    print("finished: " + OUT_CSV)
