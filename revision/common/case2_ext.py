# -*- coding: utf-8 -*-
"""
case2_ext.py
============
方針（2026-11-29 決定）に沿った共通部品:
  - 参照解は「窓つき」（反射体の開口で切り取った入射に、無限に広い面の応答を適用）と「無限」の2種類
  - Case 2（周期スリット）の C_r は、モードマッチングで伝搬円板の外まで求められる
    （開口の正規化アドミタンス k_perp / k。伝搬成分では cos(theta)、円板の外ではその解析接続）
  - 提案法は「伝搬のみ」（k_max = k）と「台を拡張」（k_max > k）の両方を同じ関数で計算
反射体は原稿と同じ開いた線分（y = Y_BC、長さ L）。周波数・長さ・音源位置は Problem で指定。
"""
import os, sys
import numpy as np
from scipy.special import hankel1
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_setup as ps
import groove_bem_compare as gc
from mode_matching_utils import mode_matching, ky_complex

NORD = 8


def kperp(v, k):
    return np.array([ky_complex(x, k) for x in np.atleast_1d(v)])


def refl(case, kx0, k):
    """反射係数。case: 'rigid'（剛）, 'slit'（Case 2）, 'absorb'（全成分で R = 0）。戻り値 R, kxn, kyn"""
    if case == "rigid":
        return np.array([1.0 + 0j]), np.array([kx0]), kperp(kx0, k)
    if case == "absorb":
        return np.array([0.0 + 0j]), np.array([kx0]), kperp(kx0, k)
    R, kxn = mode_matching(kx0, k, ps.T_SLIT, ps.A_SLIT, NORD, NORD, 0.0, complex(ky_complex(kx0, k)) / k)
    kxn = np.real(kxn)
    return R, kxn, kperp(kxn, k)


def windowed_reference(case, pb, ox, oy, kmax_over_k=3.0, evan_ref=True, window=None, dk=0.05, dx=None):
    """
    窓つきの参照解。window: 窓の全幅 [m]（既定は反射体の長さ L）。
    kmax_over_k <= 1 かつ evan_ref=False で、原稿の方式（伝搬成分のみ）に一致する。
    """
    k = pb.k; W = pb.L if window is None else window
    hs = pb.src[1] - ps.Y_BC
    dx = min(0.002, hs / 20) if dx is None else dx
    xb = np.arange(-W / 2, W / 2 + dx / 2, dx)
    pbnd = 0.25j * hankel1(0, k * np.hypot(xb - pb.src[0], hs))
    kmax = kmax_over_k * k
    kx = np.arange(-kmax, kmax + dk / 2, dk); kx = kx[np.abs(np.abs(kx) - k) > 1e-6]
    A = (dx / np.sqrt(2 * np.pi)) * (np.exp(-1j * np.outer(kx, xb)) @ pbnd)
    yh = oy - ps.Y_BC
    out = np.zeros((len(oy), len(ox)), complex)
    for a, k0 in zip(A, kx):
        R, kxn, kyn = refl(case, k0, k)
        sel = np.ones(len(R), bool) if evan_ref else (np.abs(kyn.imag) < 1e-8)
        if np.any(sel):
            out += (dk / np.sqrt(2 * np.pi)) * a * (np.exp(1j * np.outer(yh, kyn[sel])) * R[sel][None, :]) @ np.exp(1j * np.outer(kxn[sel], ox))
    XX, YY = np.meshgrid(ox, oy)
    return (0.25j * hankel1(0, k * np.hypot(XX - pb.src[0], YY - pb.src[1])) + out).ravel()


def build_B(case, k, kmax_over_k, dk):
    """波数格子（半刻みずらし）、C_r、規格化アドミタンス Z0*B（波数領域）"""
    kmax = kmax_over_k * k
    m = int(np.floor(kmax / dk)); grid = dk * (np.arange(-m, m + 1) + 0.5); grid = grid[np.abs(grid) <= kmax]
    M = len(grid); Cr = np.zeros((M, M), complex)
    for col, kg0 in enumerate(grid):
        R, kxn, _ = refl(case, kg0, k)
        for Rn, kx in zip(R, kxn):
            if abs(kx) <= kmax + dk / 2:
                row = int(np.argmin(np.abs(grid - kx)))
                if abs(Rn) > abs(Cr[row, col]) or (Rn == 0 and row == col):
                    Cr[row, col] = Rn
    B = np.diag(kperp(grid, k) / k) @ (np.eye(M) - Cr) @ np.linalg.inv(np.eye(M) + Cr)
    return grid, Cr, B


def bem(case, pb, Nb, pts, kmax_over_k=1.0, dk=None):
    """開いた線分の境界要素法。case='rigid' は B = 0。kmax_over_k = 1 が伝搬のみ"""
    ps._set_k(pb); k = pb.k
    m = ps.OpenSegment(pb.L, Nb); xs = m.mid[:, 0]
    Gm, Hm = gc.influence(m, m.mid, self_term=True)
    A = 0.5 * np.eye(Nb) + Hm; Bt = None
    if case != "rigid":
        dk = (2 * np.pi / pb.L) / 8 if dk is None else dk
        grid, Cr, B = build_B(case, k, kmax_over_k * (0.999 if kmax_over_k <= 1 else 1.0), dk)
        dx = (xs[-1] - xs[0]) / (len(xs) - 1)
        Bt = (np.exp(1j * np.outer(xs, grid)) * dk / (2 * np.pi)) @ B @ (np.exp(-1j * np.outer(grid, xs)) * dx)
        A = A - 1j * k * Gm @ Bt
    p = np.linalg.solve(A, gc.p_inc(m.mid))
    return gc.field(m, p, Bt, pts)
