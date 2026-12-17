# -*- coding: utf-8 -*-
"""
evanescent_extension_test.py
============================
（論文には載せない把握用）スペクトルの台を伝搬円板の外 |k_Gamma| > k まで広げた場合の誤差。
同じ式 B = beta0_hat (I - C_r)(I + C_r)^(-1) を、波数格子 [-k_max, k_max] 上でそのまま使う。
  beta0_hat = k_perp / (Z0 k)、エバネッセント成分では k_perp = +i sqrt(k_Gamma^2 - k^2)（純虚数）
  C_r はエバネッセントな入射・反射次数を含めてモードマッチングから与える（振幅は参照面 Γ 上の値）。
For internal reference only: error when the spectral support is extended beyond the propagating disk.

実行 / run:  python evanescent_extension_test.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import groove_mode_matching as gm
import groove_bem_compare as gc

K, T, W, H = gm.K, gm.T, gm.W, gm.H_REF
OUT = os.path.dirname(os.path.abspath(__file__))


def build_ext(kmax, dk):
    """拡張格子上の C_r と、規格化アドミタンス行列 Z0*B（波数領域）"""
    m = int(np.floor(kmax / dk))
    grid = dk * (np.arange(-m, m + 1) + 0.5)          # ±k と 0 にちょうど乗らないよう半刻みずらす
    grid = grid[np.abs(grid) <= kmax]
    M = len(grid)
    Cr = np.zeros((M, M), dtype=complex)
    for col, kg0 in enumerate(grid):
        R, kgn, _ = gm.groove_mm(kg0, K, T, W, H)
        R = R * np.exp(-1j * (kgn - kg0) * gc.X0)
        for Rn, kg in zip(R, kgn):
            if abs(kg) > kmax + dk / 2:
                continue
            row = int(np.argmin(np.abs(grid - kg)))
            if abs(Rn) > abs(Cr[row, col]):
                Cr[row, col] = Rn
    kp = gm.k_perp(grid, K)
    I = np.eye(M)
    B = np.diag(kp / K) @ (I - Cr) @ np.linalg.pinv(I + Cr)
    return grid, Cr, B


def to_physical(B, grid, xs):
    dk = grid[1] - grid[0]
    dx = (xs[-1] - xs[0]) / (len(xs) - 1)
    Ff = np.exp(-1j * np.outer(grid, xs)) * dx
    Fi = np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)
    return Fi @ B @ Ff


def main():
    d = np.load(os.path.join(OUT, "case3_step2_fields.npz"))
    XX, YY = np.meshgrid(d["obs_x"], d["obs_y"]); pts = np.c_[XX.ravel(), YY.ravel()]
    pA = d["pA"].ravel()
    hgt = (pts[:, 1] - gc.Y_TOP) / gc.LAM
    zones = {"all": hgt > 0, "h<0.3lam": hgt < 0.3, "0.3-1lam": (hgt >= 0.3) & (hgt < 1), "h>1lam": hgt >= 1}
    rows = ["k_max_over_k,element_m,M,cond_I_plus_Cr,norm2_Z0B," + ",".join(zones)]
    res, keep = [], {}
    dk = 2 * K / 400
    for hmax in [0.01]:
        mB = gc.Mesh(gc.slab_vertices(False), hmax); xs = mB.mid[mB.top, 0]
        for r in [0.999, 1.2, 1.5, 2.0, 3.0, 4.0, 6.0]:
            grid, Cr, B = build_ext(r * K, dk)
            s = np.linalg.svd(np.eye(len(grid)) + Cr, compute_uv=False)
            p, Bf = gc.solve(mB, to_physical(B, grid, xs)); f = gc.field(mB, p, Bf, pts)
            e = [gc.rel(f, pA, m) * 100 for m in zones.values()]
            res.append([r] + e); keep[r] = f
            rows.append(f"{r},{hmax},{len(grid)},{s[0]/s[-1]:.2e},{np.linalg.norm(B,2):.2f}," + ",".join(f"{v:.2f}" for v in e))
            print(rows[-1], flush=True)
    open(os.path.join(OUT, "evanescent_extension_test.csv"), "w").write("\n".join(rows) + "\n")
    res = np.array(res)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    a = ax[0]
    for j, z in enumerate(zones):
        a.semilogy(res[:, 0], res[:, j + 1], "o-", label=z)
    a.set_xlabel("spectral support  $k_{max} / k$"); a.set_ylabel("proposed vs geometry-resolved [%]")
    a.set_title("(a) Error versus spectral support (L = 4 m)"); a.legend(); a.grid(alpha=0.3, which="both")
    vm = 0.3 * np.percentile(np.abs(pA), 99.5)
    ext = [-2, 2, d["obs_y"][0], d["obs_y"][-1]]
    for a, r, t in [(ax[1], 0.999, "(b) |B - A|, propagating only"), (ax[2], 3.0, "(c) |B - A|, $k_{max}$ = 3k")]:
        im = a.imshow(np.abs(keep[r] - pA).reshape(XX.shape), origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=vm)
        plt.colorbar(im, ax=a, fraction=0.04); a.set_title(t); a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    plt.tight_layout(); fig.savefig(os.path.join(OUT, "evanescent_extension_test.png"))


if __name__ == "__main__":
    main()
