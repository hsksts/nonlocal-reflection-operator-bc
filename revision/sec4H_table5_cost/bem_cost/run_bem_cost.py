# -*- coding: utf-8 -*-
"""
run_bem_cost.py
===============
境界要素法の計算コストの比較（周期溝 Case 3、1500 Hz、反射体 4 m、査読者 1-5 への回答と Sec. IV F 用）。
「同じ精度を得るのに必要な計算コスト」で比べられるように、要素寸法を振って、精度とコストを同時に測る。

比べるモデル（どちらも自由空間中の閉じた剛なスラブ、厚さ 0.1 m。groove_bem_compare.py と同じ）:
  geometry : 上面の溝を形状どおりにメッシュで表す（従来の方法）       要素寸法 20, 10, 5 mm
  flat_3k  : 上面は平ら。上面に非局所アドミタンス B_Gamma を置く（提案法。スペクトルの台は 3k、bin 間隔 2k/400）
                                                                    要素寸法 20, 10, 5 mm
  参照解   : geometry の要素寸法 2.5 mm（3600 要素）。誤差はこれに対する全音圧の相対 L2 誤差（表と同じ 81 x 88 点）

測るもの（1 モデルずつ別のプロセスで実行し、最大メモリ使用量が混ざらないようにする。各 3 回測って中央値をとる）:
  要素数、作用素を作る時間（モード整合法と変換。flat_3k のみ）、影響係数の組み立て時間、LU 分解の時間、求解の時間、
  合計時間、最大メモリ使用量、参照解に対する誤差

実行 / usage（Windows のコマンドプロンプト、このファイルのあるフォルダで）:
  python run_bem_cost.py            （全部。参照解 1 回 + 6 モデル x 3 回。10 分程度）
  python run_bem_cost.py --quick    （各 1 回だけ。動作確認用）
出力:
  bem_cost_runs.csv     … 1 回の計測ごとに 1 行
  bem_cost_median.csv   … モデルごとの中央値
  bem_cost.png          … 誤差と要素数、誤差と合計時間の関係
  environment.txt       … 計算機の情報
  field_*.npy           … 観測点の音圧（81 x 88 点）
"""
import os, sys, time, json, subprocess, platform, csv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
H_LIST = [0.02, 0.01, 0.005]        # 比べる要素寸法 [m]
H_REF = 0.0025                      # 参照解の要素寸法 [m]
NREP = 3                            # 計測の回数
COLS = ["model", "h_m", "repeat", "elements", "operator_s", "assemble_s", "factor_s", "solve_s", "total_s",
        "peak_memory_GB", "baseline_memory_GB"]


def peak_memory_gb():
    """このプロセスの最大メモリ使用量 [GB]（Windows: 最大ワーキングセット、Unix: ru_maxrss）"""
    if sys.platform.startswith("win"):
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e9
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def current_memory_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except ImportError:
        return float("nan")


def worker(model, h, rep):
    """1 モデルを 1 回計算する（子プロセス）"""
    import numpy as np
    import scipy.linalg as sl
    import groove_mode_matching as gm
    import groove_bem_compare as gc
    import evanescent_extension_test as ev
    base = current_memory_gb(); K = gm.K
    ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
    XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
    top = 0.0
    if model == "geometry":
        mesh = gc.Mesh(gc.slab_vertices(True), h); Bf = None
    else:
        mesh = gc.Mesh(gc.slab_vertices(False), h)
        t0 = time.perf_counter()
        xs = mesh.mid[mesh.top, 0]
        grid, _, B = ev.build_ext(3.0 * K, 2 * K / 400)          # 波数領域の作用素（モード整合法）
        Bt = ev.to_physical(B, grid, xs)                           # 物理領域へ変換
        it = np.where(mesh.top)[0]; Bf = np.zeros((mesh.n, mesh.n), complex); Bf[np.ix_(it, it)] = Bt
        top = time.perf_counter() - t0
    t0 = time.perf_counter()
    Gm, Hm = gc.influence(mesh, mesh.mid, self_term=True)
    A = 0.5 * np.eye(mesh.n) + Hm
    if Bf is not None:
        A = A - 1j * K * Gm @ Bf
    ta = time.perf_counter() - t0
    t0 = time.perf_counter(); lu = sl.lu_factor(A); tf = time.perf_counter() - t0
    t0 = time.perf_counter(); p = sl.lu_solve(lu, gc.p_inc(mesh.mid)); ts = time.perf_counter() - t0
    res = dict(model=model, h_m=h, repeat=rep, elements=int(mesh.n), operator_s=top, assemble_s=ta, factor_s=tf, solve_s=ts,
               total_s=top + ta + tf + ts, peak_memory_GB=peak_memory_gb(), baseline_memory_GB=base)
    if rep == 0:                                                   # 音場の保存は時間の計測の外で、1 回目だけ
        np.save(os.path.join(HERE, "field_%s_h%g.npy" % (model, h)), gc.field(mesh, p, Bf, pts))
    print("RESULT " + json.dumps(res), flush=True)


def run_one(model, h, rep):
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", model, repr(h), str(rep)],
                         capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError("計算に失敗: %s h=%g\n%s" % (model, h, out.stderr[-2000:]))


def write_environment():
    import numpy, scipy
    lines = ["date: " + time.strftime("%Y-%m-%d %H:%M"), "platform: " + platform.platform(), "processor: " + platform.processor(),
             "logical CPUs: %s" % os.cpu_count(), "python: " + platform.python_version(), "numpy: " + numpy.__version__, "scipy: " + scipy.__version__]
    try:
        import psutil
        lines.append("physical memory: %.1f GB" % (psutil.virtual_memory().total / 1e9))
    except ImportError:
        pass
    open(os.path.join(HERE, "environment.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def summarize():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(os.path.join(HERE, "bem_cost_runs.csv"), encoding="utf-8")))
    ref = np.load(os.path.join(HERE, "field_geometry_h%g.npy" % H_REF))
    med = []
    for model in ["geometry", "flat_3k"]:
        for h in H_LIST:
            rr = [r for r in rows if r["model"] == model and abs(float(r["h_m"]) - h) < 1e-12]
            if not rr:
                continue
            f = np.load(os.path.join(HERE, "field_%s_h%g.npy" % (model, h)))
            m = dict(model=model, h_m=h, elements=int(rr[0]["elements"]), runs=len(rr),
                     error_vs_reference_percent=float(np.linalg.norm(f - ref) / np.linalg.norm(ref) * 100))
            for k in ["operator_s", "assemble_s", "factor_s", "solve_s", "total_s", "peak_memory_GB"]:
                m[k] = float(np.median([float(r[k]) for r in rr]))
            m["total_min_s"] = min(float(r["total_s"]) for r in rr); m["total_max_s"] = max(float(r["total_s"]) for r in rr)
            med.append(m)
    keys = ["model", "h_m", "elements", "runs", "error_vs_reference_percent", "operator_s", "assemble_s", "factor_s", "solve_s",
            "total_s", "total_min_s", "total_max_s", "peak_memory_GB"]
    with open(os.path.join(HERE, "bem_cost_median.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for m in med:
            w.writerow({k: ("%.4g" % m[k] if isinstance(m[k], float) else m[k]) for k in keys})
    print("\n%-9s %6s %8s %8s %9s %9s %9s" % ("model", "h[mm]", "elements", "error%", "total[s]", "assem[s]", "mem[GB]"))
    for m in med:
        print("%-9s %6.1f %8d %8.2f %9.2f %9.2f %9.3f" % (m["model"], m["h_m"] * 1e3, m["elements"], m["error_vs_reference_percent"], m["total_s"], m["assemble_s"], m["peak_memory_GB"]))
    # ---- 図: 誤差と要素数、誤差と合計時間 ----
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    sty = {"geometry": ("#1f77b4", "o", "grooves meshed"), "flat_3k": ("#d62728", "s", "flat + operator ($k_{\\max}=3k$)")}
    for model in ["geometry", "flat_3k"]:
        mm = [m for m in med if m["model"] == model]
        c, mk, lab = sty[model]
        for a, key in zip(ax, ["elements", "total_s"]):
            a.loglog([m[key] for m in mm], [m["error_vs_reference_percent"] for m in mm], marker=mk, color=c, label=lab)
            for m in mm:
                a.annotate("%g mm" % (m["h_m"] * 1e3), (m[key], m["error_vs_reference_percent"]), textcoords="offset points", xytext=(5, 4), fontsize=7, color=c)
    ax[0].set_xlabel("number of elements"); ax[1].set_xlabel("time of one analysis (s), median of %d runs" % NREP)
    ax[0].set_ylabel("error against the reference (%)")
    for a in ax:
        a.grid(True, which="both", lw=0.3, alpha=0.6)
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Case 3, BEM, 1500 Hz: reference = grooves meshed with %g mm elements" % (H_REF * 1e3), fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "bem_cost.png"), dpi=200); plt.close(fig)


def main():
    quick = "--quick" in sys.argv
    nrep = 1 if quick else NREP
    write_environment()
    path = os.path.join(HERE, "bem_cost_runs.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader()
        jobs = [("geometry", H_REF, 0)] + [(m, h, r) for r in range(nrep) for m in ["geometry", "flat_3k"] for h in H_LIST]
        for model, h, rep in jobs:
            t0 = time.time(); res = run_one(model, h, rep); w.writerow(res); fh.flush()
            print("%-9s h=%5.1f mm  run %d  elements=%5d  total=%7.2f s  peak=%.3f GB   (%.0f s)" % (model, h * 1e3, rep + 1, res["elements"], res["total_s"], res["peak_memory_GB"], time.time() - t0), flush=True)
    summarize()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker"); worker(sys.argv[i + 1], float(sys.argv[i + 2]), int(sys.argv[i + 3]))
    elif "--summarize" in sys.argv:
        summarize()
    else:
        main()
