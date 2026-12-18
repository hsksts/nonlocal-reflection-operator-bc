# -*- coding: utf-8 -*-
"""
run_cost_measurement.py
=======================
周期溝（Case 3）について、溝の形状をメッシュ化した従来の数値モデルと、平らな境界に非局所アドミタンスを置いた提案法の
計算時間と最大メモリ使用量を実測する（査読者1-5 への回答用）。

測るモデル（1 つずつ別のプロセスで実行し、最大メモリ使用量が混ざらないようにする）:
  有限要素法
    fem_geometry   : 溝を形状どおりにメッシュ化（参照）
    fem_flat_rigid : 平らな剛境界（溝を無視。密ブロックなしの基準）
    fem_flat_prop  : 平らな境界 + 密ブロック（伝搬成分のみ、原稿の実装と同じく系行列に直接足して分解）
    fem_flat_3k    : 平らな境界 + 密ブロック（スペクトルの台を 3k まで拡張）
  境界要素法（要素寸法は原稿と同じ。形状メッシュ 5 mm、平らな面 10 mm）
    bem_geometry   : 溝を形状どおりにメッシュ化（参照）
    bem_flat_prop  : 平らな面 + 非局所アドミタンス（伝搬成分のみ）
    bem_flat_3k    : 平らな面 + 非局所アドミタンス（台 3k）

各モデルで記録するもの:
  節点数（境界要素法は要素数）、系行列の非零成分数、LU 分解後の非零成分数（L + U、分解に必要なメモリの目安）、
  組み立て時間、分解時間、求解時間、最大メモリ使用量（プロセス全体の最大値と、ライブラリ読み込み直後の値）、
  溝をメッシュ化した参照解との相対 L2 誤差（全音圧）

実行 / usage（Windows のコマンドプロンプト、このファイルのあるフォルダで）:
  pip install psutil                       （最初の 1 回だけ）
  python run_cost_measurement.py           （要素寸法 0.01 m と 0.005 m、全モデル）
  python run_cost_measurement.py 0.01      （要素寸法を指定）
出力:
  cost_measurement.csv    … 1 モデル 1 行
  cost_measurement.png    … 分解時間と最大メモリ使用量の棒グラフ
  environment.txt         … 計算機の情報（CPU、メモリ、numpy / scipy の版）
所要時間の目安: 0.01 m で数分、0.005 m で 30 分〜1 時間（0.005 m の形状メッシュの分解だけで約 8 分）。
"""
import os, sys, time, json, subprocess, platform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
OUT_CSV = os.path.join(HERE, "cost_measurement.csv")
FEM_MODELS = ["fem_geometry", "fem_flat_rigid", "fem_flat_prop", "fem_flat_3k"]
BEM_MODELS = ["bem_geometry", "bem_flat_prop", "bem_flat_3k"]
COLUMNS = ["method", "model", "h_m", "unknowns", "system_nnz", "lu_nnz", "assemble_s", "factor_s", "solve_s",
           "total_s", "peak_memory_GB", "baseline_memory_GB", "error_vs_geometry_percent", "note"]


# ---------------------------------------------------------------------------
# メモリ使用量 / memory
# ---------------------------------------------------------------------------
def peak_memory_gb():
    """このプロセスの最大メモリ使用量 [GB]（Windows: 最大ワーキングセット、Unix: ru_maxrss）"""
    if sys.platform.startswith("win"):
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e9
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6     # macOS はバイト、Linux はキロバイト


def current_memory_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except ImportError:
        return float("nan")


# ---------------------------------------------------------------------------
# 1 モデルの計測（子プロセスで実行）/ worker
# ---------------------------------------------------------------------------
def worker(model, h):
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    import groove_mode_matching as gm
    import groove_bem_compare as gc
    import evanescent_extension_test as ev
    import fem_structured as fs
    from fem_structured import FemModel
    base_mem = current_memory_gb()
    K, L = gm.K, 4.0
    ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
    res = dict(method=model.split("_")[0], model=model, h_m=h, note="")

    if model.startswith("fem"):
        if model == "fem_geometry":
            t0 = time.perf_counter(); A, b, info = groove_fem(h); ta = time.perf_counter() - t0
            t0 = time.perf_counter(); lu = splu(A); tf = time.perf_counter() - t0
            t0 = time.perf_counter(); p = lu.solve(b); ts = time.perf_counter() - t0
            field = sample_full(info, p, ox, oy, np)
            res.update(unknowns=A.shape[0], system_nnz=A.nnz, lu_nnz=lu.L.nnz + lu.U.nnz)
        else:
            t0 = time.perf_counter()
            fm = FemModel(h); A = fm.base_matrix()
            if model != "fem_flat_rigid":
                kr = 0.999 if model == "fem_flat_prop" else 3.0
                grid, _, B = ev.build_ext(kr * K, (2 * np.pi / L) / 8)
                # 反射体の節点どうしの密ブロック -i k S_b F^-1 B F（反射体の節点の行・列だけを作り、余分なメモリを使わない）
                xs = fm.x[fm.refl]; dk = grid[1] - grid[0]; dx = (xs[-1] - xs[0]) / (len(xs) - 1)
                Ff = np.exp(-1j * np.outer(grid, xs)) * dx
                Fi = np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)
                blk = -1j * fm.k * (fm.Sb[np.ix_(fm.refl, fm.refl)] @ ((Fi @ B) @ Ff))
                del Ff, Fi, B
                rr, cc = np.meshgrid(fm.refl, fm.refl, indexing="ij")
                A = (A + sp.csc_matrix((blk.ravel(), (rr.ravel(), cc.ravel())), shape=A.shape)).tocsc()
                res["note"] = f"M={len(grid)}; reflector nodes={len(fm.refl)}"
            ta = time.perf_counter() - t0
            t0 = time.perf_counter(); lu = splu(A); tf = time.perf_counter() - t0
            t0 = time.perf_counter(); p = lu.solve(fm.rhs()); ts = time.perf_counter() - t0
            field = fm.sample(p, ox, oy)
            res.update(unknowns=fm.n, system_nnz=A.nnz, lu_nnz=lu.L.nnz + lu.U.nnz)
        res.update(assemble_s=ta, factor_s=tf, solve_s=ts)
        np.save(os.path.join(HERE, f"field_{model}_h{h:g}.npy"), field)
        ref = os.path.join(HERE, f"field_fem_geometry_h{h:g}.npy")

    else:
        XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
        t0 = time.perf_counter()
        if model == "bem_geometry":
            mesh = gc.Mesh(gc.slab_vertices(True), 0.005); Bt = None
        else:
            mesh = gc.Mesh(gc.slab_vertices(False), 0.01); xs = mesh.mid[mesh.top, 0]
            kr = 0.999 if model == "bem_flat_prop" else 3.0
            grid, _, B = ev.build_ext(kr * K, 2 * K / 400)
            Bt = ev.to_physical(B, grid, xs); res["note"] = f"M={len(grid)}"
        Gm, Hm = gc.influence(mesh, mesh.mid, self_term=True)
        A = 0.5 * np.eye(mesh.n) + Hm
        if Bt is not None:
            it = np.where(mesh.top)[0]; Bf = np.zeros((mesh.n, mesh.n), complex); Bf[np.ix_(it, it)] = Bt
            A = A - 1j * K * Gm @ Bf
        else:
            Bf = None
        ta = time.perf_counter() - t0
        import scipy.linalg as sl
        t0 = time.perf_counter(); lu = sl.lu_factor(A); tf = time.perf_counter() - t0
        t0 = time.perf_counter(); p = sl.lu_solve(lu, gc.p_inc(mesh.mid)); ts = time.perf_counter() - t0
        field = gc.field(mesh, p, Bf, pts)
        res.update(unknowns=mesh.n, system_nnz=mesh.n ** 2, lu_nnz=mesh.n ** 2, assemble_s=ta, factor_s=tf, solve_s=ts)
        res["h_m"] = 0.005 if model == "bem_geometry" else 0.01
        np.save(os.path.join(HERE, f"field_{model}.npy"), field)
        ref = os.path.join(HERE, "field_bem_geometry.npy")

    res["total_s"] = res["assemble_s"] + res["factor_s"] + res["solve_s"]
    res["peak_memory_GB"] = peak_memory_gb(); res["baseline_memory_GB"] = base_mem
    if os.path.exists(ref) and not model.endswith("geometry"):
        r = np.load(ref); res["error_vs_geometry_percent"] = float(np.linalg.norm(field - r) / np.linalg.norm(r) * 100)
    else:
        res["error_vs_geometry_percent"] = float("nan")
    print("RESULT " + json.dumps(res), flush=True)


def groove_fem(h):
    """溝を形状どおりにメッシュ化した有限要素法の系（run_fem_groove.py と同じ組み立て）"""
    import numpy as np
    import scipy.sparse as sp
    import groove_mode_matching as gm
    import groove_bem_compare as gc
    import fem_structured as fs
    K, T, W, H, L = gm.K, gm.T, gm.W, gm.H_REF, 4.0
    x = np.linspace(fs.XMIN, fs.XMAX, int(round((fs.XMAX - fs.XMIN) / h)) + 1)
    y = np.linspace(fs.YMIN - H, fs.YMAX, int(round((fs.YMAX - fs.YMIN + H) / h)) + 1)
    nx, ny = len(x), len(y)
    X, Y = np.meshgrid(x, y); P = np.c_[X.ravel(), Y.ravel()]
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
    n00 = (j * nx + i).ravel(); n10 = n00 + 1; n01 = n00 + nx; n11 = n01 + 1
    alt = ((i + j) % 2 == 0).ravel()
    t1 = np.where(alt[:, None], np.c_[n00, n10, n11], np.c_[n00, n10, n01])
    t2 = np.where(alt[:, None], np.c_[n00, n11, n01], np.c_[n10, n11, n01])
    tri = np.r_[t1, t2]
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    cen = (a + b + c) / 3
    xm = np.mod(cen[:, 0] + L / 2 - gc.X0, T)
    in_groove = (np.abs(cen[:, 0]) < L / 2) & (xm < W)
    keep = (cen[:, 1] > fs.YMIN) | in_groove
    tri, a, b, c, cen = tri[keep], a[keep], b[keep], c[keep], cen[keep]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    gx = np.c_[b[:, 1] - c[:, 1], c[:, 1] - a[:, 1], a[:, 1] - b[:, 1]] / (2 * area[:, None])
    gy = np.c_[c[:, 0] - b[:, 0], a[:, 0] - c[:, 0], b[:, 0] - a[:, 0]] / (2 * area[:, None])
    def sfac(cc, lo, hi, left, right):
        s = np.zeros_like(cc)
        if left:
            m = cc < lo + fs.TPML; s[m] += fs.SMAX * ((lo + fs.TPML - cc[m]) / fs.TPML) ** 2
        if right:
            m = cc > hi - fs.TPML; s[m] += fs.SMAX * ((cc[m] - (hi - fs.TPML)) / fs.TPML) ** 2
        return 1.0 + 1j * s / K
    s = sfac(cen[:, 0], fs.XMIN, fs.XMAX, True, True) * sfac(cen[:, 1], fs.YMIN, fs.YMAX, False, True)
    Ke = (gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :]) * (area / s)[:, None, None]
    Me = (area / 12.0)[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None]
    I = np.repeat(tri, 3, axis=1).ravel(); J = np.tile(tri, (1, 3)).ravel()
    n = nx * ny
    A = sp.csc_matrix((Ke.ravel() - K ** 2 * Me.ravel(), (I, J)), shape=(n, n))
    jb = int(round(H / h))
    xi = np.arange(nx - 1); xmid = 0.5 * (x[:-1] + x[1:]); eb = xi[np.abs(xmid) > L / 2]
    nb0 = jb * nx + eb; nb1 = nb0 + 1
    Ib = np.r_[nb0, nb0, nb1, nb1]; Jb = np.r_[nb0, nb1, nb0, nb1]
    Vb = np.r_[2, 1, 1, 2].repeat(len(eb)) * h / 6.0
    A = A - 1j * K * sp.csc_matrix((Vb.astype(complex), (Ib, Jb)), shape=(n, n))
    act = np.unique(tri)
    A = A[act][:, act].tocsc()
    src = int(np.argmin(np.hypot(P[act, 0], P[act, 1])))
    rhs = np.zeros(len(act), complex); rhs[src] = 1.0
    return A, rhs, dict(x=x, y=y, nx=nx, ny=ny, act=act)


def sample_full(info, p_act, ox, oy, np):
    from scipy.interpolate import RegularGridInterpolator
    full = np.zeros(info["nx"] * info["ny"], complex); full[info["act"]] = p_act
    f = RegularGridInterpolator((info["y"], info["x"]), full.reshape(info["ny"], info["nx"]))
    XX, YY = np.meshgrid(ox, oy)
    return f(np.c_[YY.ravel(), XX.ravel()])


# ---------------------------------------------------------------------------
# 全体の実行 / driver
# ---------------------------------------------------------------------------
def write_environment():
    import numpy, scipy
    lines = [f"date: {time.strftime('%Y-%m-%d %H:%M')}", f"platform: {platform.platform()}",
             f"processor: {platform.processor()}", f"logical CPUs: {os.cpu_count()}",
             f"python: {sys.version.split()[0]}", f"numpy: {numpy.__version__}", f"scipy: {scipy.__version__}"]
    try:
        import psutil
        lines.append(f"physical memory: {psutil.virtual_memory().total/1e9:.1f} GB")
    except ImportError:
        lines.append("physical memory: (psutil not installed)")
    open(os.path.join(HERE, "environment.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def run_one(model, h):
    print(f"--- {model}  h = {h} m", flush=True)
    t0 = time.perf_counter()
    pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", model, str(h)],
                        capture_output=True, text=True)
    res = None
    for line in pr.stdout.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
    if res is None:
        print(pr.stdout[-2000:], pr.stderr[-3000:])
        res = dict(method=model.split("_")[0], model=model, h_m=h, note="failed (see console)")
    line = ",".join(str(res.get(c, "")) if not isinstance(res.get(c), float) else f"{res[c]:.4g}" for c in COLUMNS)
    open(OUT_CSV, "a", encoding="utf-8").write(line + "\n")
    print(f"    done in {time.perf_counter() - t0:.1f} s: " + line, flush=True)


def plot():
    import csv
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")) if r.get("factor_s") not in ("", None)]
    if not rows:
        return
    labels = [f"{r['model']}\nh={float(r['h_m'])*1000:g} mm" for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(max(8, 1.1 * len(rows)), 4.2))
    for a, key, title in [(ax[0], "factor_s", "factorization time (s)"), (ax[1], "peak_memory_GB", "peak memory (GB)")]:
        v = [float(r[key]) for r in rows]
        col = ["#4C72B0" if "geometry" in r["model"] else ("#8C8C8C" if "rigid" in r["model"] else "#DD8452") for r in rows]
        a.bar(range(len(v)), v, color=col); a.set_xticks(range(len(v))); a.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        a.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "cost_measurement.png"), dpi=150)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        worker(sys.argv[2], float(sys.argv[3])); sys.exit(0)
    hs = [float(a) for a in sys.argv[1:]] or [0.01, 0.005]
    write_environment()
    if not os.path.exists(OUT_CSV):
        open(OUT_CSV, "w", encoding="utf-8").write(",".join(COLUMNS) + "\n")
    for model in BEM_MODELS:
        run_one(model, 0.0)
    for h in hs:
        for model in FEM_MODELS:
            run_one(model, h)
    plot()
    print("finished: " + OUT_CSV)
