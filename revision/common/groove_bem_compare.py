# -*- coding: utf-8 -*-
"""
groove_bem_compare.py
=====================
査読対応 Case 3 候補・段階2:
底が閉じた剛な周期溝を「形状どおりにメッシュ化した境界要素法」と、
「平らな面に非局所アドミタンス B_Gamma を置いた提案法」を、同じ有限長の物体で比較する。
Step 2: geometry-resolved BEM of a finite grooved rigid slab versus the proposed
nonlocal-admittance BEM on a flat slab of the same size.

比較する3つのモデル（いずれも自由空間中の閉じた剛体スラブ、上面 y = Y_TOP、長さ L）
  A: 上面に溝を切ったスラブ（全面剛）              ... 参照（幾何解像）
  B: 上面が平らなスラブ、上面に B_Gamma、他の面は剛 ... 提案法
  D: 上面が平らな剛スラブ                          ... 溝の効果の大きさを見るための基準

定式化 / formulation（時間規約 exp(-i omega t)、n は流体領域から見た外向き法線＝物体内向き）
  0.5 p(x) + int p dG/dn ds - i k int G (Bt p) ds = p_inc(x),   Bt = Z0 * B_Gamma
  G = (i/4) H0^(1)(k r)。一定要素・選点法（投稿コード bem_solver_v2_single_fixed.py と同じ規約）。
  閉じた物体の外部問題なので内部固有周波数に注意: スラブ厚 0.1 m の内部ディリクレ固有値は
  k >= pi/0.1 = 31.4 rad/m で、1500 Hz（k = 27.4 rad/m）はそれより下。

実行 / run:  python groove_bem_compare.py   （groove_mode_matching.py と同じフォルダに置く）
"""
import os
import time
import numpy as np
from scipy.special import hankel1, itj0y0
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import groove_mode_matching as gm

K, LAM, T, W, H = gm.K, gm.LAM, gm.T, gm.W, gm.H_REF
L = 4.0                 # 反射体（スラブ）の長さ [m]
Y_TOP = -1.5            # 上面（参照面 Γ）の y 座標 [m]
THICK = 0.10            # スラブの厚さ [m]
X0 = 0.5 * (T - W)      # 溝の左端の位置ずれ（溝を各周期の中央に置く）[m]
SRC = np.array([0.0, 0.0])
OBS_X = np.linspace(-2.0, 2.0, 81)
OBS_Y = np.linspace(-1.45, 1.95, 86)
OUT = os.path.dirname(os.path.abspath(__file__))
XI, WG = np.polynomial.legendre.leggauss(8)


# ---------------------------------------------------------------------------
# 形状（多角形の頂点列、流体を左手に見る向き＝物体を時計回り）/ geometry
# ---------------------------------------------------------------------------
def slab_vertices(grooved):
    """上面を左→右にたどり、右側面、下面、左側面で閉じる。法線 (t_y, -t_x) は物体内向き。"""
    pts = [(-L / 2, Y_TOP)]
    if grooved:
        nper = int(round(L / T))
        for i in range(nper):
            xa = -L / 2 + i * T + X0
            xb = xa + W
            pts += [(xa, Y_TOP), (xa, Y_TOP - H), (xb, Y_TOP - H), (xb, Y_TOP)]
    pts += [(L / 2, Y_TOP), (L / 2, Y_TOP - THICK), (-L / 2, Y_TOP - THICK)]
    return np.array(pts)


def mesh_polygon(verts, hmax):
    """各辺を hmax 以下の一定要素に等分割する。戻り値: 端点1, 端点2, 上面フラグ"""
    r1, r2, top = [], [], []
    nv = len(verts)
    for i in range(nv):
        a, b = verts[i], verts[(i + 1) % nv]
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / hmax - 1e-9)))
        s = np.linspace(0, 1, n + 1)
        for j in range(n):
            p, q = a + (b - a) * s[j], a + (b - a) * s[j + 1]
            r1.append(p); r2.append(q)
            top.append(abs(p[1] - Y_TOP) < 1e-12 and abs(q[1] - Y_TOP) < 1e-12)
    return np.array(r1), np.array(r2), np.array(top)


class Mesh:
    def __init__(self, verts, hmax):
        self.r1, self.r2, self.top = mesh_polygon(verts, hmax)
        v = self.r2 - self.r1
        self.len = np.linalg.norm(v, axis=1)
        self.mid = 0.5 * (self.r1 + self.r2)
        self.half = 0.5 * v
        self.nrm = np.c_[v[:, 1], -v[:, 0]] / self.len[:, None]   # 物体内向き
        self.n = len(self.len)


# ---------------------------------------------------------------------------
# 境界積分 / boundary integrals
# ---------------------------------------------------------------------------
def influence(mesh, pts, self_term=False, chunk=400):
    """
    Gm[l, m] = int_m G ds,  Hm[l, m] = int_m dG/dn ds  （選点 pts[l]、要素 m）
    self_term=True のとき対角の Gm を解析積分に置き換え、Hm の対角は 0（直線要素）。
    """
    npt = len(pts)
    Gm = np.zeros((npt, mesh.n), dtype=complex)
    Hm = np.zeros((npt, mesh.n), dtype=complex)
    for s in range(0, npt, chunk):
        P = pts[s:s + chunk]
        g = np.zeros((len(P), mesh.n), dtype=complex)
        h = np.zeros_like(g)
        for xi, w in zip(XI, WG):
            q = mesh.mid + mesh.half * xi                       # (n, 2)
            d = q[None, :, :] - P[:, None, :]                   # y - x
            r = np.linalg.norm(d, axis=2)
            r = np.maximum(r, 1e-14)
            g += w * 0.25j * hankel1(0, K * r)
            drdn = np.einsum("lmj,mj->lm", d, mesh.nrm) / r
            h += w * (-0.25j * K) * hankel1(1, K * r) * drdn
        Gm[s:s + chunk] = g * (mesh.len / 2)[None, :]
        Hm[s:s + chunk] = h * (mesh.len / 2)[None, :]
    if self_term:
        idx = np.arange(mesh.n)
        a = K * mesh.len / 2
        v = np.array([complex(*itj0y0(ai)) for ai in a])        # int_0^a (J0 + iY0) dt
        Gm[idx, idx] = 0.25j * 2 * v / K
        Hm[idx, idx] = 0.0
    return Gm, Hm


def p_inc(pts):
    return 0.25j * hankel1(0, K * np.linalg.norm(pts - SRC[None, :], axis=1))


def solve(mesh, Bt=None):
    """Bt: 上面要素（x の昇順）に作用する規格化アドミタンス行列。None なら全面剛。"""
    Gm, Hm = influence(mesh, mesh.mid, self_term=True)
    A = 0.5 * np.eye(mesh.n) + Hm
    Bfull = None
    if Bt is not None:
        it = np.where(mesh.top)[0]
        Bfull = np.zeros((mesh.n, mesh.n), dtype=complex)
        Bfull[np.ix_(it, it)] = Bt
        A = A - 1j * K * Gm @ Bfull
    p = np.linalg.solve(A, p_inc(mesh.mid))
    return p, Bfull


def field(mesh, p, Bfull, pts):
    Gm, Hm = influence(mesh, pts)
    out = p_inc(pts) - Hm @ p
    if Bfull is not None:
        out = out + 1j * K * Gm @ (Bfull @ p)
    return out


# ---------------------------------------------------------------------------
# 非局所アドミタンス（投稿コードと同じ構成）/ nonlocal admittance
# ---------------------------------------------------------------------------
def build_Cr_shifted(Mbin):
    """溝を各周期の中央へずらした配置の C_r。R_n に exp(-i 2 pi n X0 / T) を掛ける。"""
    grid = np.linspace(-K, K, Mbin)
    Cr = np.zeros((Mbin, Mbin), dtype=complex)
    for col, kg0 in enumerate(grid):
        kg0c = np.clip(kg0, -K * (1 - 1e-9), K * (1 - 1e-9))
        R, kgn, _ = gm.groove_mm(kg0c, K, T, W, H)
        R = R * np.exp(-1j * (kgn - kg0c) * X0)   # 溝の左端は x = -L/2 + i T + X0（L/T は整数）
        for Rn, kg in zip(R, kgn):
            if abs(kg) > K * (1 + 1e-6):
                continue
            row = int(np.argmin(np.abs(grid - kg)))
            if abs(Rn) > abs(Cr[row, col]):
                Cr[row, col] = Rn
    return Cr, grid


def build_Bt(Cr, grid, xs, rcond=None):
    """Bt = F_inv diag(k_perp/k) (I - C_r) pinv(I + C_r) F_fwd   （= Z0 * B_Gamma）"""
    M = len(grid)
    I = np.eye(M)
    kp = np.sqrt(K**2 - grid**2 + 0j)
    kw = {} if rcond is None else {"rcond": rcond}
    B = np.diag(kp / K) @ (I - Cr) @ np.linalg.pinv(I + Cr, **kw)
    dk = grid[1] - grid[0]
    dx = (xs[-1] - xs[0]) / (len(xs) - 1)
    Ff = np.exp(-1j * np.outer(grid, xs)) * dx
    Fi = np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)
    return Fi @ B @ Ff


def rel(p, q, mask=None):
    if mask is None:
        mask = np.ones(p.shape, bool)
    return float(np.linalg.norm((p - q)[mask]) / np.linalg.norm(q[mask]))


def main():
    XX, YY = np.meshgrid(OBS_X, OBS_Y)
    pts = np.c_[XX.ravel(), YY.ravel()]
    hgt = (pts[:, 1] - Y_TOP) / LAM
    bands = {"all": hgt > 0, "h<0.3lam": hgt < 0.3, "0.3-1lam": (hgt >= 0.3) & (hgt < 1.0),
             "h>1lam": hgt >= 1.0, "h>1lam,|x|<1m": (hgt >= 1.0) & (np.abs(pts[:, 0]) < 1.0)}
    log = []

    # ---- A: 幾何解像（要素寸法を変えて収束確認）----
    pA = {}
    for hmax in [0.01, 0.005, 0.0025]:
        t0 = time.perf_counter()
        mA = Mesh(slab_vertices(True), hmax)
        p, _ = solve(mA)
        t1 = time.perf_counter()
        pA[hmax] = field(mA, p, None, pts)
        log.append(("A_geometry", hmax, mA.n, t1 - t0))
        print(f"A hmax={hmax}: N={mA.n}, solve {t1-t0:.1f}s")
    ref = pA[0.0025]
    conv = {h: rel(pA[h], ref) for h in [0.01, 0.005]}

    # ---- D: 平らな剛スラブ ----
    mF = Mesh(slab_vertices(False), 0.01)
    t0 = time.perf_counter(); pD_b, _ = solve(mF); tD = time.perf_counter() - t0
    pD = field(mF, pD_b, None, pts)
    log.append(("D_flat_rigid", 0.01, mF.n, tD))

    # ---- B: 提案法（M と要素寸法を変える）----
    res = {}
    pB_main = None
    for hmax, Mbin in [(0.01, 200), (0.01, 100), (0.01, 50), (0.01, 35), (4.0 / 120, 200)]:
        mB = Mesh(slab_vertices(False), hmax)
        xs = mB.mid[mB.top, 0]
        Cr, grid = build_Cr_shifted(Mbin)
        t0 = time.perf_counter()
        Bt = build_Bt(Cr, grid, xs)
        p, Bfull = solve(mB, Bt)
        tB = time.perf_counter() - t0
        pB = field(mB, p, Bfull, pts)
        res[(hmax, Mbin)] = pB
        log.append((f"B_proposed_M{Mbin}", hmax, mB.n, tB))
        if (hmax, Mbin) == (0.01, 200):
            pB_main = pB
        print(f"B hmax={hmax:.4f} M={Mbin}: N={mB.n}, eps={rel(pB, ref)*100:.2f}%")

    # ---- 誤差表 ----
    rows = ["model,band,rel_L2_error_percent"]
    for name, b in bands.items():
        rows.append(f"B_proposed(h=0.01;M=200) vs A,{name},{rel(pB_main, ref, b)*100:.2f}")
    for name, b in bands.items():
        rows.append(f"D_flat_rigid vs A,{name},{rel(pD, ref, b)*100:.2f}")
    for (hmax, Mbin), pB in res.items():
        rows.append(f"B_proposed(h={hmax:.4f};M={Mbin}) vs A,all,{rel(pB, ref)*100:.2f}")
    for h, e in conv.items():
        rows.append(f"A(h={h}) vs A(h=0.0025),all,{e*100:.2f}")
    rows.append("")
    rows.append("model,hmax_m,elements,solve_time_s")
    rows += [f"{a},{b:.4f},{c},{d:.2f}" for a, b, c, d in log]
    open(os.path.join(OUT, "case3_step2_errors.csv"), "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))
    np.savez_compressed(os.path.join(OUT, "case3_step2_fields.npz"), obs_x=OBS_X, obs_y=OBS_Y,
                        pA=ref.reshape(XX.shape), pB=pB_main.reshape(XX.shape), pD=pD.reshape(XX.shape))

    # ---- 図 ----
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
    ext = [OBS_X[0], OBS_X[-1], OBS_Y[0], OBS_Y[-1]]
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.6))
    vmax = np.percentile(np.abs(ref), 99.5)
    dmax = 0.3 * vmax
    panels = [("(a) A: geometry-resolved BEM  |p|", np.abs(ref), "Reds", vmax),
              ("(b) B: proposed (flat + $B_\\Gamma$)  |p|", np.abs(pB_main), "Reds", vmax),
              ("(c) D: flat rigid slab  |p|", np.abs(pD), "Reds", vmax),
              ("(d) |A - D|: effect of the grooves", np.abs(ref - pD), "Blues", dmax),
              ("(e) |B - A|: error of the proposed model", np.abs(pB_main - ref), "Blues", dmax)]
    for a, (ttl, dat, cm, vm) in zip(ax.ravel()[:5], panels):
        im = a.imshow(dat.reshape(XX.shape), origin="lower", extent=ext, cmap=cm, vmin=0, vmax=vm, aspect="equal")
        plt.colorbar(im, ax=a, fraction=0.04)
        a.plot([-L / 2, L / 2], [Y_TOP, Y_TOP], "k-", lw=2)
        a.plot(*SRC, "k*", ms=6)
        a.set_ylim(Y_TOP - 0.15, OBS_Y[-1])
        a.set_title(ttl); a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    a = ax[1, 1]
    hs = np.unique(np.round(hgt, 6))
    eB = [rel(pB_main, ref, np.isclose(hgt, h)) * 100 for h in hs]
    eD = [rel(pD, ref, np.isclose(hgt, h)) * 100 for h in hs]
    a.semilogy(hs, eB, label="B: proposed vs A")
    a.semilogy(hs, eD, "--", label="D: flat rigid vs A")
    a.set_xlabel("height above $\\Gamma$ / $\\lambda$"); a.set_ylabel("relative $L^2$ error per row [%]")
    a.set_title("(f) Error versus height"); a.legend(); a.grid(alpha=0.3, which="both")
    a = ax[1, 2]
    Ms = [35, 50, 100, 200]
    a.plot(Ms, [rel(res[(0.01, m)], ref) * 100 for m in Ms], "o-", label="all heights")
    a.plot(Ms, [rel(res[(0.01, m)], ref, bands["h>1lam"]) * 100 for m in Ms], "s--", label="height > 1 $\\lambda$")
    a.set_xlabel("spectral bins M"); a.set_ylabel("relative $L^2$ error [%]")
    a.set_title("(g) Proposed model: error versus M"); a.legend(); a.grid(alpha=0.3)
    a = ax[1, 3]
    mA = Mesh(slab_vertices(True), 0.01)
    a.plot(np.r_[mA.r1[:, 0], mA.r1[0, 0]], np.r_[mA.r1[:, 1], mA.r1[0, 1]], "k-", lw=0.8)
    a.plot(mA.mid[:, 0], mA.mid[:, 1], "r.", ms=2)
    a.set_xlim(-2.02, -1.5); a.set_ylim(Y_TOP - 0.12, Y_TOP + 0.04); a.set_aspect("equal")
    a.set_title("(h) Mesh of model A near the left end (h = 0.01 m)"); a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "case3_step2_comparison.png"))


if __name__ == "__main__":
    main()
