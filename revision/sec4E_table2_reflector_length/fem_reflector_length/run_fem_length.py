# -*- coding: utf-8 -*-
"""
run_fem_length.py
=================
有限要素法（原稿と同じ定式化、構造格子）で、反射体の長さ L を変えた計算を行う。
目的: 有限要素法の誤差を「反射体の端の寄与」と「要素寸法による誤差」に切り分ける。
      L = 4 m では両者が重なるので、L = 16 m で要素寸法を変え、無限の参照解に対する誤差を調べる。

モデル（1 モデル 1 プロセスで計算し、最大メモリが混ざらないようにする）:
  case1        : 平らな剛面（作用素なし）
  case2_prop   : 周期スリット、提案法（伝搬成分のみの作用素、密ブロック）
  case2_3k     : 周期スリット、提案法（スペクトルの台を 3k に広げた作用素、密ブロック）
  case2_local  : 周期スリット、局所反応モデル（開口で 1/Z0、剛な部分で 0）
参照解: 無限面の参照解（Case 1 は鏡像音源、Case 2 は ../bem_reflector_length/reference_B.py、次数 8、エバネッセント成分あり）
        窓つきの参照解（窓の幅 L、伝搬成分のみ。Sec. IV B の定義）
誤差: 観測領域（81 x 88 点）での全音圧の相対 L2 誤差。音源から 0.05 m 以内の点は除く（39_fem_mesh_convergence_infinite と同じ）。
領域: x in [-(L/2 + 1), L/2 + 1]、y in [-1.5, 3]。PML の厚さ 1 m（原稿と同じ）。
疎行列の直接法: SciPy の SuperLU。並べ替えは、構造格子の幾何学的な入れ子分割を自前で作って与える（既定）。
  横長の領域（16 m）では MMD_AT_PLUS_A の並べ替えが帯行列なみに悪くなり、0.005 m ではメモリが足りなくなるため。
  環境変数 FEM_ORDERING=MMD_AT_PLUS_A で SuperLU 側の並べ替えに切り替えられる（比較用）。

実行 / usage（Windows のコマンドプロンプト、このファイルのあるフォルダで）:
  python run_fem_length.py                      （L = 16 m、要素寸法 0.01、0.00625、0.005 m。先に L = 4 m・0.01 m で動作確認）
  python run_fem_length.py --L 16 --h 0.01 0.00625
  python run_fem_length.py --L 4 8 16 --h 0.01
  python run_fem_length.py --L 16 --h 0.00625 0.005 --models case2_prop_n2   （作用素のフロケ次数を 2 にした場合。表 I の設定との照合用）
出力: fem_length.csv（1 行 1 計算、追記）、field_<model>_L<L>_h<h>.npy（観測点の音場）、environment.txt
所要時間とメモリの目安（12 論理コア・34 GB の Windows PC、未実測の見積もり）:
  L = 16 m、0.01 m（節点数 81 万）: 4 モデルで 5〜10 分、5 GB 程度
  L = 16 m、0.00625 m（208 万）: 20〜30 分、10 GB 程度
  L = 16 m、0.005 m（325 万）: 40〜80 分、15〜20 GB 程度
"""
import os, sys, time, json, subprocess, platform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "bem_reflector_length"))
OUT_CSV = os.path.join(HERE, "fem_length.csv")
MODELS = ["case1", "case2_local", "case2_prop", "case2_3k"]
COLUMNS = ["L_m", "h_m", "elements_per_wavelength", "model", "unknowns", "reflector_nodes", "M", "lu_nnz", "assemble_s", "factor_s",
           "solve_s", "peak_memory_GB", "error_vs_infinite_percent", "error_vs_windowed_percent", "note"]
FREQ, ORDER = 1500.0, 8
ORDERING = os.environ.get("FEM_ORDERING", "ND")     # "ND"（既定、入れ子分割）または SuperLU の permc_spec（"MMD_AT_PLUS_A" など）


def peak_memory_gb():
    """このプロセスの最大メモリ使用量（GB）"""
    if platform.system() == "Windows":
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 1e9
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1e9 if platform.system() == "Darwin" else v / 1e6


def nested_dissection(nx, ny, leaf=48):
    """
    構造格子（節点番号 = j * nx + i）の並べ替え。入れ子分割（長いほうの辺を中央の 1 列で二分し、分離線を最後に番号づけ）。
    下辺（j = 0。反射体の節点どうしが密に結合する）は全体の最後に置く。戻り値: 新しい順に並べた節点番号
    """
    import numpy as np
    out = []
    stack = [(0, nx - 1, 1, ny - 1, False)]
    seps = []
    def rec(i0, i1, j0, j1):
        w, hgt = i1 - i0 + 1, j1 - j0 + 1
        if w <= 0 or hgt <= 0:
            return
        if w * hgt <= leaf or (w <= 2 and hgt <= 2):
            jj, ii = np.meshgrid(np.arange(j0, j1 + 1), np.arange(i0, i1 + 1), indexing="ij")
            out.append((jj * nx + ii).ravel()); return
        if w >= hgt:
            m = (i0 + i1) // 2
            rec(i0, m - 1, j0, j1); rec(m + 1, i1, j0, j1)
            out.append(np.arange(j0, j1 + 1) * nx + m)
        else:
            m = (j0 + j1) // 2
            rec(i0, i1, j0, m - 1); rec(i0, i1, m + 1, j1)
            out.append(m * nx + np.arange(i0, i1 + 1))
    sys.setrecursionlimit(10000)
    rec(0, nx - 1, 1, ny - 1)
    out.append(np.arange(nx))
    perm = np.concatenate(out)
    assert len(perm) == nx * ny and len(np.unique(perm)) == nx * ny
    return perm


def observation():
    import numpy as np
    ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
    XX, YY = np.meshgrid(ox, oy)
    return ox, oy, np.c_[XX.ravel(), YY.ravel()]


def worker(model, L, h):
    """1 モデルを解いて、観測点の音場を保存する"""
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    import paper_setup as ps
    import case2_ext as cx
    import fem_structured as fs
    fs.XMIN, fs.XMAX = -(L / 2 + 1.0), L / 2 + 1.0          # 領域の幅を反射体の長さに合わせる（PML 1 m）
    ox, oy, _ = observation()
    t0 = time.perf_counter()
    fm = fs.FemModel(h, freq=FREQ, L=L); A = fm.base_matrix(); b = fm.rhs()
    r = fm.refl; xs = fm.x[r]; note, M = "", 0
    Srr = fm.Sb[np.ix_(r, r)]
    if model == "case2_local":
        # 局所反応モデル: 開口（x mod T < aT）で正規化アドミタンス 1、剛な部分で 0
        beta = np.where(np.mod(xs, ps.T_SLIT) < ps.A_SLIT * ps.T_SLIT - 1e-9, 1.0, 0.0)
        blk = (-1j * fm.k * (Srr @ sp.diags(beta))).tocoo()
        A = (A + sp.csc_matrix((blk.data, (r[blk.row], r[blk.col])), shape=A.shape)).tocsc()
    elif model in ("case2_prop", "case2_3k", "case2_prop_n2"):
        # 非局所項 -i k S_b F^-1 B F を、反射体の節点どうしの密ブロックとして系行列に足す（原稿の実装）
        cx.NORD = 2 if model.endswith("_n2") else ORDER      # "_n2": 作用素のフロケ次数を 2 で打ち切る（表 I の設定）。参照解は ORDER のまま
        dk = (2 * np.pi / L) / 8                               # 波数の刻み（19_fem_consistent と同じ。4 m の既存の値と比べられるようにする）
        grid, _, B = cx.build_B("slit", fm.k, 3.0 if model == "case2_3k" else 0.999, dk)
        M = len(grid); dx = (xs[-1] - xs[0]) / (len(xs) - 1)
        F = np.exp(-1j * np.outer(grid, xs)) * dx
        UB = -1j * fm.k * (Srr @ (np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi))) @ B
        rr, cc = np.meshgrid(r, r, indexing="ij")
        A = (A + sp.csc_matrix(((UB @ F).ravel(), (rr.ravel(), cc.ravel())), shape=A.shape)).tocsc()
        del UB, F, rr, cc
        note = f"dense block {len(r)}x{len(r)}; operator order {cx.NORD}"
    ta = time.perf_counter() - t0
    t0 = time.perf_counter()
    if ORDERING == "ND":
        # 構造格子の幾何学的な入れ子分割で並べ替えてから、並べ替えなし・対角ピボットで分解する
        perm = nested_dissection(fm.nx, fm.ny)
        lu = splu(A[perm][:, perm].tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        tf = time.perf_counter() - t0
        t0 = time.perf_counter(); p = np.empty(fm.n, complex); p[perm] = lu.solve(b[perm]); ts = time.perf_counter() - t0
    else:
        lu = splu(A, permc_spec=ORDERING); tf = time.perf_counter() - t0
        t0 = time.perf_counter(); p = lu.solve(b); ts = time.perf_counter() - t0
    resid = float(np.linalg.norm(A @ p - b) / np.linalg.norm(b))
    np.save(os.path.join(HERE, f"field_{model}_L{L:g}_h{h:g}.npy"), fm.sample(p, ox, oy))
    res = dict(L_m=L, h_m=h, model=model, unknowns=int(A.shape[0]), reflector_nodes=int(len(r)), M=int(M), lu_nnz=int(lu.L.nnz + lu.U.nnz),
               assemble_s=ta, factor_s=tf, solve_s=ts, peak_memory_GB=peak_memory_gb(),
               note=(note + f" ordering {ORDERING}; residual {resid:.1e}").strip())
    print("RESULT " + json.dumps(res), flush=True)


def references(L):
    """無限面の参照解と窓つきの参照解（観測点）。一度計算したら references_L<L>.npz に保存して再利用する"""
    import numpy as np
    import paper_setup as ps
    import case2_ext as cx
    from reference_B import ref_cont
    f = os.path.join(HERE, f"references_L{L:g}.npz")
    if os.path.exists(f):
        return dict(np.load(f))
    ox, oy, pts = observation(); pb = ps.Problem(freq=FREQ, L=L)
    d = dict(case1_inf=ps.ref_rigid(pb, pts), case2_inf=ref_cont(pb, ox, oy, True, True, nord=ORDER),
             case1_win=cx.windowed_reference("rigid", pb, ox, oy, 0.9999, False),
             case2_win=cx.windowed_reference("slit", pb, ox, oy, 0.9999, False))
    np.savez_compressed(f, **d)
    return d


def fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def run_one(model, L, h, refs):
    import numpy as np
    import paper_setup as ps
    print(f"--- L = {L:g} m  h = {h:g} m  {model}", flush=True)
    pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", model, str(L), str(h)], capture_output=True, text=True)
    for line in pr.stdout.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
            _, _, pts = observation(); mask = np.hypot(pts[:, 0], pts[:, 1]) > 0.05
            fld = np.load(os.path.join(HERE, f"field_{model}_L{L:g}_h{h:g}.npy"))
            c = "case1" if model == "case1" else "case2"
            res["error_vs_infinite_percent"] = float(ps.rel(fld, refs[c + "_inf"], mask))
            res["error_vs_windowed_percent"] = float(ps.rel(fld, refs[c + "_win"], mask))
            res["elements_per_wavelength"] = float(ps.Problem(freq=FREQ).lam / h)
            row = ",".join(fmt(res.get(k, "")) for k in COLUMNS)
            open(OUT_CSV, "a", encoding="utf-8").write(row + "\n"); print("    " + row, flush=True)
            return
    print(pr.stdout[-2000:], pr.stderr[-3000:])
    open(OUT_CSV, "a", encoding="utf-8").write(f"{L:g},{h:g},,{model},failed\n")


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], float(sys.argv[3]), float(sys.argv[4])); sys.exit(0)
    args = sys.argv[1:]; Ls, hs, ms, key = [], [], [], None
    for a in args:
        if a in ("--L", "--h", "--models"):
            key = a
        elif key == "--models":
            ms.append(a)
        elif key == "--L":
            Ls.append(float(a))
        elif key == "--h":
            hs.append(float(a))
    default = not Ls and not hs and not ms
    Ls = Ls or [16.0]; hs = hs or [0.01, 0.00625, 0.005]
    import numpy, scipy
    open(os.path.join(HERE, "environment.txt"), "w", encoding="utf-8").write(
        f"date: {time.strftime('%Y-%m-%d %H:%M')}\nplatform: {platform.platform()}\nprocessor: {platform.processor()}\n"
        f"logical CPUs: {os.cpu_count()}\npython: {platform.python_version()}\nnumpy: {numpy.__version__}\nscipy: {scipy.__version__}\n")
    if not os.path.exists(OUT_CSV):
        open(OUT_CSV, "w", encoding="utf-8").write(",".join(COLUMNS) + "\n")
    jobs = ([(4.0, 0.01)] if default else []) + [(L, h) for L in Ls for h in hs]   # 既定では、先に 4 m・0.01 m で既存の値と照合する
    for L, h in jobs:
        refs = references(L)
        for m in (ms or MODELS):
            run_one(m, L, h, refs)
    print("finished: " + OUT_CSV)
