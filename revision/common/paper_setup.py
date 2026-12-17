# -*- coding: utf-8 -*-
"""
paper_setup.py
==============
投稿原稿（JASA-14830）の境界要素法の設定を、高速に再計算するための共通部品。
  - 反射体: 開いた線分（長さ L、y = Y_BC）。原稿の bem_solver_v2_single_fixed.py と同じ定式化
      (0.5 I + H - i k G Bt) p = p_inc,   Bt = Z0 * B_Gamma
  - Case 1: 剛平面（C_r = I）
  - Case 2: 周期スリット（剛部 gamma = 0、開口 gamma = cos(theta_inc)、原稿の mode_matching_utils.py を使用）
  - 無限に広い境界に対する参照解（線音源の平面波展開。入射のエバネッセント成分も含む）
Common building blocks that reproduce the BEM setting of the submitted manuscript.
"""
import os, sys
import numpy as np
from scipy.special import hankel1
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import groove_bem_compare as gc            # 影響係数の積分ルーチンを流用
from mode_matching_utils import mode_matching, ky_complex

C0, RHO = 343.5, 1.205
Y_BC = -1.5
T_SLIT, A_SLIT, N_ORD = 0.20, 0.50, 2


class Problem:
    """周波数・反射体長さ・音源位置をまとめた設定"""
    def __init__(self, freq=1500.0, L=4.0, src=(0.0, 0.0)):
        self.f, self.L, self.src = freq, L, np.array(src, float)
        self.k = 2 * np.pi * freq / C0
        self.lam = C0 / freq


class OpenSegment:
    """開いた線分の一定要素メッシュ（法線は (0, -1)＝壁向き）"""
    def __init__(self, L, Nb):
        xs = np.linspace(-L / 2, L / 2, Nb + 1)
        self.r1 = np.c_[xs[:-1], np.full(Nb, Y_BC)]
        self.r2 = np.c_[xs[1:], np.full(Nb, Y_BC)]
        v = self.r2 - self.r1
        self.len = np.linalg.norm(v, axis=1)
        self.mid = 0.5 * (self.r1 + self.r2)
        self.half = 0.5 * v
        self.nrm = np.c_[v[:, 1], -v[:, 0]] / self.len[:, None]
        self.n = Nb
        self.top = np.ones(Nb, bool)


def _set_k(pb):
    gc.K = pb.k            # groove_bem_compare の積分ルーチンはモジュール変数 K, SRC を参照する
    gc.SRC = pb.src


def cr_case2(pb, M):
    """原稿 cr_builder_v2.py と同じ規則の C_r（[-k, k] の一様格子、最近傍 bin、重複時は絶対値の大きい方）"""
    k = pb.k
    grid = np.linspace(-k, k, M)
    Cr = np.zeros((M, M), dtype=complex)
    for col, kx0 in enumerate(grid):
        g2 = float(np.cos(np.arcsin(np.clip(kx0 / k, -1, 1))))
        R, kxn = mode_matching(kx0, k, T_SLIT, A_SLIT, N_ORD, N_ORD, 0.0, g2)
        for Rn, kx in zip(R, np.real(kxn)):
            if abs(kx) > k * (1 + 1e-6):
                continue
            row = int(np.argmin(np.abs(grid - kx)))
            if abs(Rn) > abs(Cr[row, col]):
                Cr[row, col] = Rn
    return Cr, grid


def solve_segment(pb, Nb, Cr=None, grid=None, pts=None):
    """開いた線分の境界要素法。Cr=None なら剛（Case 1）。戻り値: 観測点の音圧"""
    _set_k(pb)
    m = OpenSegment(pb.L, Nb)
    Gm, Hm = gc.influence(m, m.mid, self_term=True)
    A = 0.5 * np.eye(Nb) + Hm
    Bt = None
    if Cr is not None:
        Bt = gc.build_Bt(Cr, grid, m.mid[:, 0])
        A = A - 1j * pb.k * Gm @ Bt
    p = np.linalg.solve(A, gc.p_inc(m.mid))
    return gc.field(m, p, Bt, pts)


def ref_rigid(pb, pts):
    """無限剛平面（鏡像法）"""
    d = np.hypot(pts[:, 0] - pb.src[0], pts[:, 1] - pb.src[1])
    di = np.hypot(pts[:, 0] - pb.src[0], pts[:, 1] - (2 * Y_BC - pb.src[1]))
    return 0.25j * (hankel1(0, pb.k * d) + hankel1(0, pb.k * di))


def ref_slit(pb, x, y, ntheta=6000):
    """
    無限周期スリット（Case 2）の参照解。x, y は 1 次元配列、戻り値 (len(y), len(x))。
    伝搬する入射成分: モードマッチングの伝搬次数を合成（原稿と同じく伝搬次数のみ）。
    エバネッセントな入射成分: 原稿のモデルでは開口のアドミタンス cos(theta) が 0 になり剛壁反射。
      → 「鏡像法の反射場 −（伝搬入射成分の剛壁反射）」として厳密に加える。
    """
    k = pb.k
    yh, ys = y - Y_BC, pb.src[1] - Y_BC
    xi, w = np.polynomial.legendre.leggauss(ntheta)
    th = 0.5 * np.pi * xi * (1 - 1e-12)
    out = np.zeros((len(y), len(x)), dtype=complex)
    rig = np.zeros_like(out)
    xr = x - pb.src[0]
    for t, wq in zip(th, 0.5 * np.pi * w):
        kx0, kp0 = k * np.sin(t), k * np.cos(t)
        R, kxn = mode_matching(kx0, k, T_SLIT, A_SLIT, N_ORD, N_ORD, 0.0, float(np.cos(t)))
        kxn = np.real(kxn)
        # 原稿の座標: スリットの位相原点は x = 0（絶対座標）。音源が x = 0 でない場合も絶対座標で合成する
        kyn = np.array([ky_complex(v, k) for v in kxn])
        sel = np.abs(kyn.imag) < 1e-12
        c = (1j / (4 * np.pi)) * wq * np.exp(1j * kp0 * ys - 1j * kx0 * pb.src[0])
        out += (np.exp(1j * np.outer(yh, kyn[sel])) * (c * R[sel])[None, :]) @ np.exp(1j * np.outer(kxn[sel], x))
        rig += c * np.outer(np.exp(1j * kp0 * yh), np.exp(1j * kx0 * x))
    XX, YY = np.meshgrid(x, y)
    pts = np.c_[XX.ravel(), YY.ravel()]
    d = np.hypot(pts[:, 0] - pb.src[0], pts[:, 1] - pb.src[1])
    di = np.hypot(pts[:, 0] - pb.src[0], pts[:, 1] - (2 * Y_BC - pb.src[1]))
    p_dir = (0.25j * hankel1(0, pb.k * d)).reshape(XX.shape)
    r_img = (0.25j * hankel1(0, pb.k * di)).reshape(XX.shape)
    return p_dir + out + (r_img - rig)


def rel(p, q, mask=None):
    p, q = np.ravel(p), np.ravel(q)
    if mask is None:
        mask = np.ones(p.shape, bool)
    return float(np.linalg.norm((p - q)[mask]) / np.linalg.norm(q[mask]) * 100)
