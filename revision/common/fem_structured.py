# -*- coding: utf-8 -*-
"""
fem_structured.py
=================
投稿原稿の有限要素法（fem_solver_v2_single_fixed.py）と同じ定式化を、構造格子の三角形メッシュ（1次要素）で
組み立てる高速版。メッシュ寸法 h を自由に変えられるようにして、メッシュ収束と計算コストを調べる。
  領域: x in [-3, 3], y in [-1.5, 3]（内部 [-2, 2] x [-1.5, 2]、吸収層の厚さ 1 m、原稿と同じ）
  系:   (K - k^2 M - i k S_b Bt) p = b,  b は音源節点の単位荷重、Bt = Z0 * B_Gamma（反射体 [-L/2, L/2] 上）
  吸収層: 原稿と同じ形（要素重心の係数 s = s_x s_y で K を割る。sigma_max = 50、2乗分布）
  下辺のうち反射体の外側（吸収層の中）: 原稿と同じく特性インピーダンス終端（正規化アドミタンス 1）
Structured-mesh reimplementation of the manuscript's FEM formulation.
"""
import numpy as np
import scipy.sparse as sp

C0, RHO = 343.5, 1.205
XMIN, XMAX, YMIN, YMAX, TPML, SMAX = -3.0, 3.0, -1.5, 3.0, 1.0, 50.0


class FemModel:
    def __init__(self, h, freq=1500.0, L=4.0):
        self.h, self.k, self.L = h, 2 * np.pi * freq / C0, L
        nx, ny = int(round((XMAX - XMIN) / h)) + 1, int(round((YMAX - YMIN) / h)) + 1
        self.nx, self.ny = nx, ny
        self.x, self.y = np.linspace(XMIN, XMAX, nx), np.linspace(YMIN, YMAX, ny)
        X, Y = np.meshgrid(self.x, self.y)                      # 節点番号 = j * nx + i（j: y 方向）
        self.pts = np.c_[X.ravel(), Y.ravel()]
        self.n = nx * ny
        i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
        n00 = (j * nx + i).ravel(); n10 = n00 + 1; n01 = n00 + nx; n11 = n01 + 1
        alt = ((i + j) % 2 == 0).ravel()                        # 対角線の向きを交互にして異方性を抑える
        t1 = np.where(alt[:, None], np.c_[n00, n10, n11], np.c_[n00, n10, n01])
        t2 = np.where(alt[:, None], np.c_[n00, n11, n01], np.c_[n10, n11, n01])
        self.tri = np.r_[t1, t2]
        self._assemble()

    def _s(self, c, lo, hi, left, right):
        s = np.zeros_like(c)
        if left:
            m = c < lo + TPML; s[m] += SMAX * ((lo + TPML - c[m]) / TPML) ** 2
        if right:
            m = c > hi - TPML; s[m] += SMAX * ((c[m] - (hi - TPML)) / TPML) ** 2
        return 1.0 + 1j * s / self.k

    def _assemble(self):
        P, T = self.pts, self.tri
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        gx = np.c_[b[:, 1] - c[:, 1], c[:, 1] - a[:, 1], a[:, 1] - b[:, 1]] / (2 * area[:, None])
        gy = np.c_[c[:, 0] - b[:, 0], a[:, 0] - c[:, 0], b[:, 0] - a[:, 0]] / (2 * area[:, None])
        cen = (a + b + c) / 3
        s = self._s(cen[:, 0], XMIN, XMAX, True, True) * self._s(cen[:, 1], YMIN, YMAX, False, True)
        Ke = (gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :]) * (area / s)[:, None, None]
        Me = (area / 12.0)[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None]
        I = np.repeat(T, 3, axis=1).ravel(); J = np.tile(T, (1, 3)).ravel()
        self.K = sp.csc_matrix((Ke.ravel(), (I, J)), shape=(self.n, self.n))
        self.M = sp.csc_matrix((Me.ravel().astype(complex), (I, J)), shape=(self.n, self.n))
        # 下辺（y = YMIN）の境界質量行列。節点番号は 0..nx-1
        e = np.arange(self.nx - 1)
        Ib = np.r_[e, e, e + 1, e + 1]; Jb = np.r_[e, e + 1, e, e + 1]
        Vb = np.r_[2, 1, 1, 2].repeat(self.nx - 1) * self.h / 6.0
        self.Sb = sp.csc_matrix((Vb.astype(complex), (Ib, Jb)), shape=(self.nx, self.nx))
        self.refl = np.where((self.x >= -self.L / 2 - 1e-9) & (self.x <= self.L / 2 + 1e-9))[0]
        self.out = np.setdiff1d(np.arange(self.nx), self.refl)
        self.src = int(np.argmin(np.hypot(P[:, 0], P[:, 1])))

    def base_matrix(self):
        """反射体が剛の場合の系行列（反射体の外側の下辺は特性インピーダンス終端）"""
        D = sp.lil_matrix((self.n, self.n), dtype=complex)
        So = self.Sb[np.ix_(self.out, self.out)].tocoo()
        D[self.out[So.row], self.out[So.col]] = So.data
        return (self.K - self.k ** 2 * self.M - 1j * self.k * D.tocsc()).tocsc()

    def lowrank_factors(self, B, grid):
        """
        非局所項 -i k S_b Fi B Ff を U @ V の形で返す（U: n x M、V: M x n、階数は高々 M）。
        B: 波数領域の規格化アドミタンス（M x M）、grid: 波数格子
        """
        xs = self.x[self.refl]
        dk = grid[1] - grid[0]; dx = (xs[-1] - xs[0]) / (len(xs) - 1)
        Ff = np.exp(-1j * np.outer(grid, xs)) * dx
        Fi = np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)
        Srr = self.Sb[np.ix_(self.refl, self.refl)]
        U = np.zeros((self.n, len(grid)), complex); U[self.refl] = -1j * self.k * (Srr @ (Fi @ B))
        V = np.zeros((len(grid), self.n), complex); V[:, self.refl] = Ff
        return U, V

    def rhs(self):
        b = np.zeros(self.n, complex); b[self.src] = 1.0
        return b

    def sample(self, p, ox, oy):
        """観測格子への双線形補間"""
        from scipy.interpolate import RegularGridInterpolator
        f = RegularGridInterpolator((self.y, self.x), p.reshape(self.ny, self.nx))
        XX, YY = np.meshgrid(ox, oy)
        return f(np.c_[YY.ravel(), XX.ravel()])
