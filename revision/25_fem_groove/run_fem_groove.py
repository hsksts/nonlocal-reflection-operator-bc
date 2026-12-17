# -*- coding: utf-8 -*-
"""
run_fem_groove.py
=================
周期溝（底が閉じた剛な矩形溝、周期 0.20 m、幅 0.10 m、深さ 0.02 m、20 個）を有限要素法で検証する。
  G: 溝を形状どおりにメッシュ化した有限要素法（参照）。構造格子を y = -1.52 m まで延ばし、溝の中だけ要素を残す
  P: 平らな境界に非局所アドミタンス B_Gamma を置いた提案法（伝搬のみ／台を 3k まで拡張）
  R: 平らな剛境界（溝を無視した場合）
3 つとも同じ要素寸法の構造格子・同じ吸収層・同じ音源。反射体の外側の下辺は、原稿と同じ特性インピーダンス終端。
有限要素法どうしの比較なので、要素寸法による位相誤差は互いにほぼ相殺される。
計るもの: 音場の差（全音圧に対する相対 L2）、節点数、非零成分数、行列の分解時間。
使い方 / usage:  python run_fem_groove.py 0.01        （要素寸法 [m]。0.02 と 0.05 を割り切る値: 0.01, 0.005, 0.0025）
"""
import os, sys, time, resource
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import RegularGridInterpolator
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import groove_mode_matching as gm
import groove_bem_compare as gc
import evanescent_extension_test as ev
import fem_structured as fs
from fem_structured import FemModel

K, T, W, H, L = gm.K, gm.T, gm.W, gm.H_REF, 4.0
ox, oy = np.linspace(-2, 2, 81), np.linspace(-1.45, 1.95, 88)
XX, YY = np.meshgrid(ox, oy); pts = np.c_[XX.ravel(), YY.ravel()]
mask = np.hypot(pts[:, 0], pts[:, 1]) > 0.05


def groove_fem(h):
    """溝を形状どおりにメッシュ化した系。戻り値: 系行列（有効な節点のみ）、右辺、格子情報"""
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
    xm = np.mod(cen[:, 0] + L / 2 - gc.X0, T)                       # 溝の左端は x = -L/2 + i T + X0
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
    # 反射体の外側（|x| > L/2）の下辺 y = YMIN: 特性インピーダンス終端
    jb = int(round(H / h))                                           # y = YMIN の行番号
    xi = np.arange(nx - 1); xmid = 0.5 * (x[:-1] + x[1:]); eb = xi[np.abs(xmid) > L / 2]
    nb0 = jb * nx + eb; nb1 = nb0 + 1
    Ib = np.r_[nb0, nb0, nb1, nb1]; Jb = np.r_[nb0, nb1, nb0, nb1]
    Vb = np.r_[2, 1, 1, 2].repeat(len(eb)) * h / 6.0
    A = A - 1j * K * sp.csc_matrix((Vb.astype(complex), (Ib, Jb)), shape=(n, n))
    act = np.unique(tri)
    A = A[act][:, act].tocsc()
    src = int(np.argmin(np.hypot(P[act, 0], P[act, 1])))
    rhs = np.zeros(len(act), complex); rhs[src] = 1.0
    return A, rhs, dict(x=x, y=y, nx=nx, ny=ny, act=act, n_elem=len(tri))


def sample_full(info, p_act):
    full = np.zeros(info["nx"] * info["ny"], complex); full[info["act"]] = p_act
    f = RegularGridInterpolator((info["y"], info["x"]), full.reshape(info["ny"], info["nx"]))
    return f(np.c_[pts[:, 1], pts[:, 0]])


def nonlocal_solve(fm, lu, p1, grid, B):
    xs = fm.x[fm.refl]; dk = grid[1] - grid[0]; dx = (xs[-1] - xs[0]) / (len(xs) - 1)
    Vr = np.exp(-1j * np.outer(grid, xs)) * dx
    Ur = -1j * fm.k * (fm.Sb[np.ix_(fm.refl, fm.refl)] @ ((np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)) @ B))
    M = len(grid); VZ = np.zeros((M, M), complex); u = np.zeros(fm.n, complex)
    for c in range(M):
        u[fm.refl] = Ur[:, c]; VZ[:, c] = Vr @ lu.solve(u)[fm.refl]
    y = np.linalg.solve(np.eye(M) + VZ, Vr @ p1[fm.refl]); u[fm.refl] = Ur @ y
    return p1 - lu.solve(u), Ur @ Vr


hgt = (pts[:, 1] - fs.YMIN) / gm.LAM
zones = {"all": mask, "h<0.3lam": mask & (hgt < 0.3), "0.3-1lam": mask & (hgt >= 0.3) & (hgt < 1), "h>1lam": mask & (hgt >= 1)}
out = os.path.join(HERE, "fem_groove.csv")
if not os.path.exists(out):
    open(out, "w").write("h_m,quantity," + ",".join(zones) + "\n")
for h in [float(a) for a in sys.argv[1:]]:
    # --- G: 形状をメッシュ化 ---
    t0 = time.perf_counter(); AG, bG, info = groove_fem(h); taG = time.perf_counter() - t0
    nnzG, nG = AG.nnz, AG.shape[0]
    t0 = time.perf_counter(); luG = splu(AG); tfG = time.perf_counter() - t0
    fG = sample_full(info, luG.solve(bG)); del luG, AG
    # --- R, P: 平らな境界 ---
    fm = FemModel(h); A0 = fm.base_matrix(); nnz0 = A0.nnz
    t0 = time.perf_counter(); lu = splu(A0); tf0 = time.perf_counter() - t0
    p1 = lu.solve(fm.rhs()); fR = fm.sample(p1, ox, oy)
    dk = (2 * np.pi / L) / 8
    gp, _, Bp = ev.build_ext(0.999 * K, dk); ge, _, Be = ev.build_ext(3.0 * K, dk)
    t0 = time.perf_counter(); pp, _ = nonlocal_solve(fm, lu, p1, gp, Bp); tp = time.perf_counter() - t0
    t0 = time.perf_counter(); pe, blk = nonlocal_solve(fm, lu, p1, ge, Be); te = time.perf_counter() - t0
    fP, fE = fm.sample(pp, ox, oy), fm.sample(pe, ox, oy)
    del lu
    # 密ブロックを足して分解し直す場合の時間（原稿の実装に相当）
    tn = float("nan")
    if h >= 0.0099:
        rr, cc = np.meshgrid(fm.refl, fm.refl, indexing="ij")
        A2 = (A0 + sp.csc_matrix((blk.ravel(), (rr.ravel(), cc.ravel())), shape=A0.shape)).tocsc()
        t0 = time.perf_counter(); splu(A2); tn = time.perf_counter() - t0
    def row(q, a, b):
        return f"{h},{q}," + ",".join(f"{np.linalg.norm((a-b)[m])/np.linalg.norm(b[m])*100:.2f}" for m in zones.values())
    lines = [row("flat rigid (grooves ignored) vs geometry-resolved FEM", fR, fG),
             row("proposed propagating-only vs geometry-resolved FEM", fP, fG),
             row("proposed support 3k vs geometry-resolved FEM", fE, fG),
             f"{h},cost: geometry-resolved nodes={nG} elements={info['n_elem']} nnz={nnzG} assemble={taG:.1f}s factor={tfG:.1f}s,,,,",
             f"{h},cost: flat mesh nodes={fm.n} elements={len(fm.tri)} nnz={nnz0} factor={tf0:.1f}s; reflector nodes={len(fm.refl)} dense block entries={len(fm.refl)**2},,,,",
             f"{h},cost: nonlocal low-rank solves: propagating M={len(gp)} {tp:.1f}s; support 3k M={len(ge)} {te:.1f}s; refactor with dense block={tn:.1f}s; peak memory={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB,,,,"]
    open(out, "a").write("\n".join(lines) + "\n"); print("\n".join(lines), flush=True)
    np.savez_compressed(os.path.join(HERE, f"fem_groove_fields_h{h:g}.npz"), obs_x=ox, obs_y=oy, geometry=fG, rigid=fR, prop=fP, ext3k=fE)
