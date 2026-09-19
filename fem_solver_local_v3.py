"""
fem_solver_local_v3.py
======================
2D FEM Helmholtz ソルバー（PML + 局所インピーダンス境界条件）

【目的】
  指導教員のFB「比較対象は，通常の手続きでメッシュを切って求めたBEM/FEMの解
  にすべき」への対応として追加された、Cr 法ではない通常局所アドミタンス法。

  境界条件:
      ∂p/∂n + i·k·γ(x)·p = 0   on  y = y_bc, x ∈ [x_l, x_r]
  ここで γ(x) は local_impedance.py の周期 step 関数。
  反射面外（x < x_l または x > x_r）は γ = 1（無響）として処理。

【fem_solver_v2.py (Cr 法) との違い】
  - Cr 法: 波数領域 Cr → Y → F†YF を介して非局所演算子を C 行列に組み込む
  - 本ソルバー: 境界エッジごとに γ(x) を Gauss-Legendre 積分して局所
                境界質量行列を直接組み立てる（F 行列・kx 領域は使わない）

【Spyder での実行方法】
  1. sim_config.py の★ユーザー設定を確認する
  2. このファイルを F5 で実行する

【出力ファイル（results/ フォルダ）】
  fem_loc_case{1,2}_pobs.npy    観測場の音圧
  fem_loc_case{1,2}_pref.npy    参照場（モードマッチング厳密解）
  fem_loc_case{1,2}.csv         (x, y, |p|) テーブル

【符号系について】
  v2 と同じ符号系を使用。FEM 弱形式:
      K·p − k²·M·p + (boundary term) = source
  v2 では boundary term を「−i·k·ρc·C」として実装している。
  C = (1/ρc)·M_b (γ=1 のとき) → 弱形式上は γ=1 で「−i·k·M_b·p」が加わり、
  反射係数 R = 0 (anechoic) として動作する。本ソルバーも同じ符号系。
"""

import os
import pathlib
import time
from dataclasses import dataclass
from typing import Optional, Callable

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, LinearTriInterpolator
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import meshio

import sim_config as cfg
import plot_utils as pu
import local_impedance as locimp

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "figure.dpi": 150})


# =============================================================================
# データクラス
# =============================================================================
@dataclass
class FEMLocResult:
    case_label : str
    p_obs      : np.ndarray
    obs_xx     : np.ndarray
    obs_yy     : np.ndarray
    p_ref      : Optional[np.ndarray] = None
    eps_L2     : Optional[float]      = None
    eps_L2_mag : Optional[float]      = None
    elapsed_s  : float                = 0.0


# =============================================================================
# 参照解・誤差
# =============================================================================
def _load_reference(case_label, shape):
    fname = f"ref_{case_label}.npy"
    if pathlib.Path(fname).exists():
        arr = np.load(fname).astype(np.complex128)
        if arr.shape == shape:
            return arr
        print(f"  [warn] ref shape {arr.shape} ≠ {shape}")
    return None


def _rel_l2(p, p_ref):
    """複素圧力場の相対 L2 誤差（論文式 (68) と同じ）"""
    pc    = np.asarray(p,     dtype=np.complex128).ravel()
    rc    = np.asarray(p_ref, dtype=np.complex128).ravel()
    mask  = ~np.isnan(pc) & ~np.isnan(rc)
    denom = np.linalg.norm(rc[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pc - rc)[mask]) / denom)


def _rel_l2_mag(p, p_ref):
    """振幅ベースの相対 L2 誤差（診断用）"""
    pa    = np.abs(p).ravel()
    refa  = np.abs(p_ref).ravel()
    mask  = ~np.isnan(pa) & ~np.isnan(refa)
    denom = np.linalg.norm(refa[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pa - refa)[mask]) / denom)


# =============================================================================
# v3 新規: 位置依存 γ(x) に基づく C 行列の構築
# =============================================================================
def _build_C_local(points, triangles,
                   y_bc, y_tol,
                   x_l_refl, x_r_refl,
                   gamma_reflector_func,
                   gamma_outside=1.0+0.0j):
    """
    境界（y = y_bc）上に位置依存 γ(x) を適用した境界質量行列 C を構築する。

    C[i, j] = ∫_{edges} Y_SI(x) · N_i(x) · N_j(x) dl
            = ∫_{edges} (γ(x)/ρc) · N_i(x) · N_j(x) dl

    位置 x の γ:
      x_l_refl ≤ x ≤ x_r_refl  → gamma_reflector_func(x)
      x < x_l_refl or x > x_r_refl → gamma_outside (デフォルト 1: anechoic)

    Parameters
    ----------
    points : (N, 2) ndarray
        節点座標
    triangles : (Nt, 3) int ndarray
        三角形要素の節点インデックス
    y_bc : float
        境界の y 座標
    y_tol : float
        境界節点判定の許容誤差
    x_l_refl, x_r_refl : float
        反射面の x 範囲
    gamma_reflector_func : callable
        γ(x) を返す関数（反射面内）
    gamma_outside : complex
        反射面外の γ（デフォルト 1: anechoic）

    Returns
    -------
    C : scipy.sparse.csr_matrix (num_nodes, num_nodes)
        弱形式の境界質量行列（Y_SI = γ/(ρc) を含む）
    edges_info : dict
        診断情報（edge数, reflector edge数 など）
    """
    num_nodes = points.shape[0]
    rho_c     = cfg.RHO * cfg.C

    boundary_nodes = np.where(np.abs(points[:, 1] - y_bc) < y_tol)[0]
    bnd_set        = set(boundary_nodes.tolist())

    # エッジ抽出
    edges = []
    for tri in triangles:
        for e in [(0, 1), (1, 2), (2, 0)]:
            n1, n2 = int(tri[e[0]]), int(tri[e[1]])
            if n1 in bnd_set and n2 in bnd_set:
                edges.append(tuple(sorted((n1, n2))))
    edges = list(set(edges))

    # 反射面内 / 外を分類
    n_refl_edges  = 0
    n_outer_edges = 0

    C_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)

    for n1, n2 in edges:
        x1 = points[n1, 0]
        x2 = points[n2, 0]
        x_mid = 0.5 * (x1 + x2)
        length = abs(x2 - x1)  # y=y_bc 上のエッジなので x 方向のみ

        # 順序付け（積分時に x1 < x2 で扱いたい）
        if x1 > x2:
            x1, x2 = x2, x1
            n_a, n_b = n2, n1
        else:
            n_a, n_b = n1, n2

        if x_l_refl - y_tol <= x_mid <= x_r_refl + y_tol:
            # 反射面内: γ(x) を GL 積分
            M_edge_gamma = locimp.integrate_edge_admittance_mass(
                x1, x2, gamma_reflector_func, n_gauss=5)
            n_refl_edges += 1
        else:
            # 反射面外: 定数 γ = gamma_outside（通常 anechoic = 1）
            # ∫γ·N_i·N_j dl = γ·(L/6)·[[2,1],[1,2]]
            M_edge_gamma = (length / 6.0) * np.array(
                [[2.0, 1.0], [1.0, 2.0]], dtype=complex) * gamma_outside
            n_outer_edges += 1

        # Y_SI = γ/(ρc) に変換
        M_edge_Y = M_edge_gamma / rho_c

        # アセンブル
        C_lil[n_a, n_a] += M_edge_Y[0, 0]
        C_lil[n_a, n_b] += M_edge_Y[0, 1]
        C_lil[n_b, n_a] += M_edge_Y[1, 0]
        C_lil[n_b, n_b] += M_edge_Y[1, 1]

    info = {
        "n_boundary_nodes": len(boundary_nodes),
        "n_edges_total"   : len(edges),
        "n_edges_reflect" : n_refl_edges,
        "n_edges_outer"   : n_outer_edges,
    }

    return C_lil.tocsr(), info


# =============================================================================
# K, M の組み立て（v2 と同じ。完全コピー）
# =============================================================================
def _s_factor(coord, lo, hi, k, t, sm=50.0, left=True, right=True):
    s = 0.0
    if left  and coord < lo + t:
        s += sm * ((lo + t - coord) / t) ** 2
    if right and coord > hi - t:
        s += sm * ((coord - (hi - t)) / t) ** 2
    return 1.0 + 1j * s / k


def _build_KM(points, triangles):
    """PML 含む K, M 行列の組み立て（v2 と同一）"""
    num_nodes = points.shape[0]
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    K_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)
    M_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)

    for tri in triangles:
        idx    = tri
        coords = points[idx]
        x_c, y_c = coords.mean(axis=0)

        s_x = _s_factor(x_c, x_min, x_max, cfg.K, cfg.PML_THICKNESS,
                        left=True, right=True)
        s_y = _s_factor(y_c, y_min, y_max, cfg.K, cfg.PML_THICKNESS,
                        left=False, right=True)
        s   = s_x * s_y

        area = 0.5 * abs(np.linalg.det([
            [1, coords[0, 0], coords[0, 1]],
            [1, coords[1, 0], coords[1, 1]],
            [1, coords[2, 0], coords[2, 1]],
        ]))
        grad = np.array([
            [coords[1, 1] - coords[2, 1],
             coords[2, 1] - coords[0, 1],
             coords[0, 1] - coords[1, 1]],
            [coords[2, 0] - coords[1, 0],
             coords[0, 0] - coords[2, 0],
             coords[1, 0] - coords[0, 0]],
        ]) / (2 * area)

        Ke = (grad.T @ grad) * area / s
        Me = (area / 12.0) * (np.ones((3, 3)) + np.eye(3))

        for i in range(3):
            for j in range(3):
                K_lil[idx[i], idx[j]] += Ke[i, j]
                M_lil[idx[i], idx[j]] += Me[i, j]

    return K_lil.tocsr(), M_lil.tocsr()


# =============================================================================
# 1ケース実行
# =============================================================================
def _make_gamma_func(case_label: str) -> Callable:
    """case_label に対応する γ(x) 関数を返す"""
    def _gamma(x):
        return locimp.gamma_case(
            case_label, x,
            T_slit=cfg.T_SLIT_LOCAL,
            a_slit=cfg.A_SLIT_LOCAL,
            gamma_open=cfg.LOCAL_GAMMA_OPEN,
            gamma_closed=cfg.LOCAL_GAMMA_CLOSED,
        )
    return _gamma


def _run_case(case_label,
              points, triangles,
              K_mat, M_mat,
              obs_xx, obs_yy):
    """FEM (局所インピーダンス) を 1 ケース実行する"""
    t0 = time.perf_counter()

    # C 行列の組み立て（γ(x) 位置依存）
    gamma_func = _make_gamma_func(case_label)
    x_l = -cfg.REFLECTOR_LENGTH / 2.0
    x_r =  cfg.REFLECTOR_LENGTH / 2.0
    C_csr, edge_info = _build_C_local(
        points, triangles,
        y_bc=cfg.Y_BC, y_tol=cfg.Y_TOL,
        x_l_refl=x_l, x_r_refl=x_r,
        gamma_reflector_func=gamma_func,
        gamma_outside=1.0 + 0.0j,
    )

    # システム方程式
    A = K_mat - 1j * cfg.K * cfg.RHO * cfg.C * C_csr - (cfg.K ** 2) * M_mat

    # 音源
    num_nodes = points.shape[0]
    b         = np.zeros(num_nodes, dtype=np.complex128)
    source_idx = np.argmin(np.linalg.norm(points - cfg.SOURCE_POS, axis=1))
    b[source_idx] = 1.0

    # 求解
    phi = spsolve(A.tocsr(), b)
    p   = phi   # v2 と同じ: p = phi (スケール = (i/4)H₀)

    # 観測格子へ補間
    XX, YY = np.meshgrid(obs_xx, obs_yy)
    triang = Triangulation(points[:, 0], points[:, 1], triangles)
    interp_re = LinearTriInterpolator(triang, np.real(p))
    interp_im = LinearTriInterpolator(triang, np.imag(p))
    p_obs = np.array(interp_re(XX, YY)) + 1j * np.array(interp_im(XX, YY))

    elapsed = time.perf_counter() - t0

    p_ref = _load_reference(case_label, p_obs.shape)
    if p_ref is None:
        print(f"  [warn] 参照解なし: {case_label}  期待 shape={p_obs.shape}")

    eps     = _rel_l2(p_obs, p_ref)     if p_ref is not None else None
    eps_mag = _rel_l2_mag(p_obs, p_ref) if p_ref is not None else None

    print(f"     edges: total={edge_info['n_edges_total']}, "
          f"reflector={edge_info['n_edges_reflect']}, "
          f"outer={edge_info['n_edges_outer']}")

    return FEMLocResult(
        case_label=case_label,
        p_obs=p_obs, obs_xx=obs_xx, obs_yy=obs_yy,
        p_ref=p_ref, eps_L2=eps, eps_L2_mag=eps_mag, elapsed_s=elapsed,
    )


# =============================================================================
# 描画・エクスポート
# =============================================================================
def _plot_fields(results, save_dir):
    for res in results:
        vmax = pu.get_unified_vmax(res.case_label, res.p_obs)

        pu.save_field_figure(
            res.p_obs, res.obs_xx, res.obs_yy,
            case_label=res.case_label, solver="FEM_loc",
            vmax=vmax, save_dir=save_dir,
            M_freq=None, eps_L2=res.eps_L2)

        if res.p_ref is not None:
            pu.save_diff_figure(
                res.p_obs, res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="FEM_loc",
                diff_vmax=vmax, save_dir=save_dir,
                eps_L2=res.eps_L2)


def _export_csv(res, save_dir):
    XX, YY = np.meshgrid(res.obs_xx, res.obs_yy)
    data   = np.column_stack([XX.ravel(), YY.ravel(), np.abs(res.p_obs).ravel()])
    os.makedirs(save_dir, exist_ok=True)
    fpath  = os.path.join(save_dir, f"fem_loc_{res.case_label}.csv")
    np.savetxt(fpath, data, delimiter=",",
                header="x,y,|p|", comments="", fmt="%.6e")
    print(f"  [csv] 保存 → {fpath}")


def _export_npy(res, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    stem = f"fem_loc_{res.case_label}"
    np.save(os.path.join(save_dir, f"{stem}_pobs.npy"), res.p_obs)
    if res.p_ref is not None:
        np.save(os.path.join(save_dir, f"{stem}_pref.npy"), res.p_ref)
    print(f"  [npy] 保存 → {stem}_pobs.npy")


# =============================================================================
# エントリーポイント（F5 で直接実行）
# =============================================================================
if __name__ == "__main__":

    run_cases      = cfg.RUN_CASES
    save_dir       = cfg.OUTPUT_DIR
    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y
    case_names     = {1: "case1", 2: "case2"}

    # メッシュ読み込み
    if not pathlib.Path(cfg.MESH_PATH).exists():
        raise FileNotFoundError(f"メッシュが見つかりません: {cfg.MESH_PATH}")
    mesh      = meshio.read(cfg.MESH_PATH)
    points    = mesh.points[:, :2].copy()
    triangles = mesh.cells_dict["triangle"]
    print(f"[info] 節点数={points.shape[0]}, 要素数={len(triangles)}")

    # K, M 組み立て
    print("[info] K, M 組み立て中 ...", end=" ", flush=True)
    t0 = time.perf_counter()
    K_csr, M_csr = _build_KM(points, triangles)
    print(f"完了 ({time.perf_counter() - t0:.1f} s)")

    print(f"\n{'='*60}")
    print(f"  FEM (local impedance) - v3 baseline solver")
    print(f"  γ_open  = {cfg.LOCAL_GAMMA_OPEN}")
    print(f"  γ_closed= {cfg.LOCAL_GAMMA_CLOSED}")
    print(f"  Case 2: T = {cfg.T_SLIT_LOCAL} m, a = {cfg.A_SLIT_LOCAL}")
    print(f"  γ(x) は境界エッジ毎に 5 点 Gauss-Legendre で積分")
    print(f"  システム: A = K - i·k·ρ·c·C(γ(x)) - k²·M")
    print(f"{'='*60}\n")

    results = []
    for case_id in run_cases:
        label = case_names[case_id]
        print(f"  {label} ...", flush=True)
        res = _run_case(label, points, triangles, K_csr, M_csr,
                        obs_xx, obs_yy)
        results.append(res)
        eps_str = f"ε_L2(cx)={res.eps_L2:.4f}" if res.eps_L2 is not None else "参照解なし"
        mag_str = f", ε_L2(mag)={res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else ""
        print(f"     完了 ({res.elapsed_s:.1f} s,  {eps_str}{mag_str})")
        _export_csv(res, save_dir)
        _export_npy(res, save_dir)

    _plot_fields(results, save_dir)

    # 結果サマリ
    print(f"\n{'─'*60}")
    print(f"  FEM 局所インピーダンス法 結果サマリ")
    print(f"{'─'*60}")
    print(f"  {'Case':<8}  {'ε_L2(cx)':>12}  {'ε_L2(mag)':>12}  {'t [s]':>8}")
    for res in results:
        eps_str = f"{res.eps_L2:.4f}"     if res.eps_L2     is not None else "  N/A"
        mag_str = f"{res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else "  N/A"
        print(f"  {res.case_label:<8}  {eps_str:>12}  {mag_str:>12}  {res.elapsed_s:>8.1f}")

    print("\n[完了]  Next: run postprocess_v3.py for 3-way comparison.")
