"""
bem_solver_local_v3.py
======================
2D BEM 音響シミュレーション（局所インピーダンス境界条件）

【目的】
  指導教員のFB「比較対象は，通常の手続きでメッシュを切って求めたBEM/FEMの解
  にすべき」への対応として追加された、Cr 法ではない通常局所アドミタンス法。

  境界条件:
      ∂p/∂n + i·k·γ(x)·p = 0   on  y = y_bc
  ここで γ(x) は local_impedance.py で定義される位置依存関数。

【bem_solver_v2.py (Cr 法) との違い】
  - Cr 法: 波数領域非局所演算子 B_hat = F† B F を BEM システムに組み込む
            （角度依存反射係数を厳密に表現できる）
  - 本ソルバー: 局所アドミタンス γ(x) を要素中点で評価し、B_hat = diag(γ_avg) と
                単純な対角行列で実装（角度非依存、最も標準的な実装）

【Spyder での実行方法】
  1. sim_config.py の★ユーザー設定を確認する
  2. このファイルを F5 で実行する

【出力ファイル（results/ フォルダ）】
  bem_loc_case{1,2}_pobs.npy    観測場の音圧
  bem_loc_case{1,2}_pref.npy    参照場（モードマッチング厳密解）
  bem_loc_case{1,2}.csv         (x, y, |p|) テーブル
"""

import os
import pathlib
import time
from dataclasses import dataclass
from typing import Optional, Callable

import numpy as np
import matplotlib.pyplot as plt
from scipy import special

import sim_config as cfg
import plot_utils as pu
import local_impedance as locimp

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "figure.dpi": 150})


# =============================================================================
# データクラス
# =============================================================================
@dataclass
class BEMLocResult:
    case_label : str
    Nb         : int
    p_obs      : np.ndarray
    obs_xx     : np.ndarray
    obs_yy     : np.ndarray
    p_ref      : Optional[np.ndarray] = None   # モードマッチング厳密解
    eps_L2     : Optional[float]      = None
    eps_L2_mag : Optional[float]      = None
    gamma_x    : Optional[np.ndarray] = None   # 要素中点での γ
    elapsed_s  : float                = 0.0


# =============================================================================
# グリーン関数（観測点・入射音用）
# =============================================================================
def _green2d(rp, rs, k):
    """2D グリーン関数 G = (i/4)*H₀⁽¹⁾(k|rp-rs|)"""
    r = np.linalg.norm(rp - rs)
    return 0.25j * (special.j0(r * k) + 1j * special.y0(r * k))


# =============================================================================
# GL 積分（H₀, H₁ のみ返す、i/4 や half は含まない）
# bem_solver_v2.py と同じ実装（コピー）
# =============================================================================
_GL_XI, _GL_W = np.polynomial.legendre.leggauss(6)


def _int_H0(elem, rp, k):
    val = 0.0 + 0j
    for xi, w in zip(_GL_XI, _GL_W):
        r    = elem["mid"] + elem["axis"] * xi
        dist = np.linalg.norm(rp - r)
        val += w * (special.j0(dist * k) + 1j * special.y0(dist * k))
    return val


def _int_H1_drdn(elem, rp, k):
    val = 0.0 + 0j
    n   = elem["normal"]
    for xi, w in zip(_GL_XI, _GL_W):
        r     = elem["mid"] + elem["axis"] * xi
        d     = rp - r
        dist  = np.linalg.norm(d)
        dr_dn = -np.dot(d, n) / dist
        h1    = special.j1(dist * k) + 1j * special.y1(dist * k)
        val  += w * h1 * dr_dn
    return val


# =============================================================================
# 境界要素の生成（v2 と同じ）
# =============================================================================
def _build_elements(x_left, x_right, y_bc, Nb):
    xs    = np.linspace(x_left, x_right, Nb + 1)
    elems = []
    for i in range(Nb):
        r1  = np.array([xs[i],     y_bc])
        r2  = np.array([xs[i + 1], y_bc])
        vec = r2 - r1
        L   = np.linalg.norm(vec)
        elems.append({
            "r1"      : r1,
            "r2"      : r2,
            "mid"     : 0.5 * (r1 + r2),
            "axis"    : vec / 2.0,
            "half_len": L / 2.0,
            "normal"  : np.array([vec[1], -vec[0]]) / L,
            "x1"      : xs[i],
            "x2"      : xs[i + 1],
        })
    return elems


# =============================================================================
# BEM 影響行列の組み立て（v2 と同じ）
# =============================================================================
def _assemble_HG(elems, k):
    """
    G[l,m] = (k*half/4) * Σ w_i * H₀
    H[l,m] = (-ik*half/4) * Σ w_i * H₁*dr_dn
    対角 G は itj0y0 による解析的自己積分
    """
    Nb = len(elems)
    H  = np.zeros((Nb, Nb), dtype=complex)
    G  = np.zeros((Nb, Nb), dtype=complex)

    for m, em in enumerate(elems):
        half   = em["half_len"]
        pref_g =  k * half / 4.0
        pref_h = -1j * k * half / 4.0

        for l, el in enumerate(elems):
            rl = el["mid"]
            if l != m:
                G[l, m] = pref_g * _int_H0(em, rl, k)
                H[l, m] = pref_h * _int_H1_drdn(em, rl, k)
            else:
                v = special.itj0y0(k * half)
                G[l, m] = 0.5 * complex(v[0], v[1])

    return H, G


# =============================================================================
# v3 新規: 局所アドミタンス対角行列の構築
# =============================================================================
def _build_Bhat_local(elems, gamma_func, mode="average"):
    """
    各要素 m に対して γ(x_m) を評価し、対角行列 B_hat = diag(γ_m) を返す。

    Parameters
    ----------
    elems : list of dict
        境界要素（_build_elements の出力）
    gamma_func : callable
        γ(x) を返す関数（スカラー or 配列を受け取る）
    mode : {"average", "midpoint"}
        - "average"  : 各要素上で 5 点 Gauss-Legendre 積分して γ の平均を取る
                       （要素が γ のステップを跨ぐ場合に安定）
        - "midpoint" : 要素中点で γ を評価（最も単純）

    Returns
    -------
    B_hat : (Nb, Nb) complex ndarray (diagonal)
    gamma_x : (Nb,) complex ndarray  （各要素の γ 値、診断用）
    """
    Nb = len(elems)
    gamma_x = np.zeros(Nb, dtype=complex)

    if mode == "midpoint":
        mids = np.array([el["mid"][0] for el in elems])
        gamma_x = gamma_func(mids).astype(complex)
    elif mode == "average":
        for m, em in enumerate(elems):
            gamma_x[m] = locimp.integrate_element_admittance_diag(
                em["x1"], em["x2"], gamma_func, n_gauss=5)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    B_hat = np.diag(gamma_x)
    return B_hat, gamma_x


# =============================================================================
# BEM 求解
# =============================================================================
def _solve_bem(elems, B_hat, rs, k):
    """A = 0.5*I + H + G @ B̂"""
    Nb   = len(elems)
    H, G = _assemble_HG(elems, k)
    pd   = np.array(
               [_green2d(el["mid"], rs, k) for el in elems], dtype=complex)

    A     = 0.5 * np.eye(Nb, dtype=complex) + H + G @ B_hat
    p_bnd = np.linalg.solve(A, pd)
    return p_bnd, H, G


def _compute_field(elems, p_bnd, B_hat, rs, obs_pts, k):
    """p(r) = G(r,rs) - Σ_m ( H_rm + G_rm*(B̂@p)_m )"""
    v_bnd = B_hat @ p_bnd
    p_obs = np.zeros(len(obs_pts), dtype=complex)
    for i, rp in enumerate(obs_pts):
        G_src = _green2d(rp, rs, k)
        acc   = 0.0 + 0j
        for m, em in enumerate(elems):
            half   = em["half_len"]
            pref_g =  cfg.K * half / 4.0
            pref_h = -1j * cfg.K * half / 4.0
            Grm = pref_g * _int_H0(em, rp, k)
            Hrm = pref_h * _int_H1_drdn(em, rp, k)
            acc += Hrm * p_bnd[m] + Grm * v_bnd[m]
        p_obs[i] = G_src - acc
    return p_obs


# =============================================================================
# 参照解・誤差
# =============================================================================
def _load_reference(case_label, n):
    fname = f"ref_{case_label}.npy"
    if pathlib.Path(fname).exists():
        arr = np.load(fname).astype(np.complex128).ravel()
        if arr.size == n:
            return arr
        print(f"  [warn] ref size {arr.size} ≠ {n}")
    return None


def _rel_l2(p, p_ref):
    """複素圧力場の相対 L2 誤差（論文式 (68) と同じ定義）"""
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


def _run_case(case_label, Nb, obs_xx, obs_yy, gamma_mode="average"):
    """局所インピーダンス BEM を 1 ケース実行する"""
    t0    = time.perf_counter()
    x_l   = -cfg.REFLECTOR_LENGTH / 2.0
    x_r   =  cfg.REFLECTOR_LENGTH / 2.0
    elems = _build_elements(x_l, x_r, cfg.Y_BC, Nb)

    gamma_func = _make_gamma_func(case_label)
    B_hat, gamma_x = _build_Bhat_local(elems, gamma_func, mode=gamma_mode)

    p_bnd, H_mat, G_mat = _solve_bem(elems, B_hat, cfg.SOURCE_POS, cfg.K)

    XX, YY  = np.meshgrid(obs_xx, obs_yy)
    obs_pts = np.column_stack([XX.ravel(), YY.ravel()])
    p_flat  = _compute_field(elems, p_bnd, B_hat, cfg.SOURCE_POS, obs_pts, cfg.K)
    p_obs   = p_flat.reshape(XX.shape)

    p_ref_flat = _load_reference(case_label, p_flat.size)
    if p_ref_flat is None:
        print(f"  [warn] 参照解なし: {case_label}")

    eps     = _rel_l2(p_flat, p_ref_flat)     if p_ref_flat is not None else None
    eps_mag = _rel_l2_mag(p_flat, p_ref_flat) if p_ref_flat is not None else None

    return BEMLocResult(
        case_label=case_label, Nb=Nb,
        p_obs=p_obs, obs_xx=obs_xx, obs_yy=obs_yy,
        p_ref=p_ref_flat.reshape(XX.shape) if p_ref_flat is not None else None,
        eps_L2=eps, eps_L2_mag=eps_mag,
        gamma_x=gamma_x, elapsed_s=time.perf_counter() - t0,
    )


# =============================================================================
# 描画・エクスポート
# =============================================================================
def _plot_fields(results, save_dir):
    for res in results:
        vmax = pu.get_unified_vmax(res.case_label, res.p_obs)

        pu.save_field_figure(
            res.p_obs, res.obs_xx, res.obs_yy,
            case_label=res.case_label, solver="BEM_loc",
            vmax=vmax, save_dir=save_dir,
            M_freq=None, eps_L2=res.eps_L2)

        if res.p_ref is not None:
            pu.save_diff_figure(
                res.p_obs, res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="BEM_loc",
                diff_vmax=vmax, save_dir=save_dir,
                eps_L2=res.eps_L2)


def _plot_gamma_profile(results, save_dir):
    """各 case の γ(x) プロファイルを描画する"""
    if not results:
        return
    fig, ax = plt.subplots(figsize=(7, 3))
    styles = {
        "case1": dict(color="#1f77b4", linestyle="-",
                      label="Case 1 (specular, $\\gamma=0$)"),
        "case2": dict(color="#d62728", linestyle="-",
                      label=f"Case 2 (periodic slit, $\\gamma_{{open}}={cfg.LOCAL_GAMMA_OPEN}$)"),
    }
    x_l = -cfg.REFLECTOR_LENGTH / 2.0
    x_r =  cfg.REFLECTOR_LENGTH / 2.0
    for res in results:
        xs = np.linspace(res.gamma_x.size and x_l or 0,
                          res.gamma_x.size and x_r or 1,
                          res.gamma_x.size)
        st = styles.get(res.case_label, {})
        ax.plot(xs, res.gamma_x.real, lw=1.5, **st)
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel(r"$\mathrm{Re}\,\gamma(x)$")
    ax.set_title("Local impedance profile $\\gamma(x)$ (BEM, $N_b$ elements)")
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_ylim(-0.1, 1.2)
    plt.tight_layout()
    if cfg.SAVE_FIGURES:
        os.makedirs(save_dir, exist_ok=True)
        fpath = os.path.join(save_dir, "bem_loc_gamma_profile.pdf")
        fig.savefig(fpath, bbox_inches="tight")
        print(f"  [fig] saved → {fpath}")
    plt.show()


def _export_csv(res, save_dir):
    XX, YY = np.meshgrid(res.obs_xx, res.obs_yy)
    data   = np.column_stack([XX.ravel(), YY.ravel(), np.abs(res.p_obs).ravel()])
    os.makedirs(save_dir, exist_ok=True)
    fpath  = os.path.join(save_dir, f"bem_loc_{res.case_label}.csv")
    np.savetxt(fpath, data, delimiter=",",
                header="x,y,|p|", comments="", fmt="%.6e")
    print(f"  [csv] 保存 → {fpath}")


def _export_npy(res, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    stem = f"bem_loc_{res.case_label}"
    np.save(os.path.join(save_dir, f"{stem}_pobs.npy"), res.p_obs)
    if res.p_ref is not None:
        np.save(os.path.join(save_dir, f"{stem}_pref.npy"), res.p_ref)
    print(f"  [npy] 保存 → {stem}_pobs.npy")


# =============================================================================
# エントリーポイント（F5 で直接実行）
# =============================================================================
if __name__ == "__main__":

    run_cases      = cfg.RUN_CASES
    Nb             = cfg.NB_FIXED
    save_dir       = cfg.OUTPUT_DIR
    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y
    case_names     = {1: "case1", 2: "case2"}

    print(f"{'='*60}")
    print(f"  BEM (local impedance) - v3 baseline solver")
    print(f"  Nb = {Nb}")
    print(f"  γ_open  = {cfg.LOCAL_GAMMA_OPEN}")
    print(f"  γ_closed= {cfg.LOCAL_GAMMA_CLOSED}")
    print(f"  Case 2: T = {cfg.T_SLIT_LOCAL} m, a = {cfg.A_SLIT_LOCAL}")
    print(f"  システム: A = 0.5*I + H + G @ diag(γ(x_m))")
    print(f"{'='*60}\n")

    results = []
    for case_id in run_cases:
        label = case_names[case_id]
        print(f"  {label} ...", end=" ", flush=True)
        res = _run_case(label, Nb, obs_xx, obs_yy, gamma_mode="average")
        results.append(res)
        eps_str = f"ε_L2(cx)={res.eps_L2:.4f}" if res.eps_L2 is not None else "参照解なし"
        mag_str = f", ε_L2(mag)={res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else ""
        print(f"完了 ({res.elapsed_s:.1f} s,  {eps_str}{mag_str})")
        _export_csv(res, save_dir)
        _export_npy(res, save_dir)

    _plot_fields(results, save_dir)
    _plot_gamma_profile(results, save_dir)

    # 結果サマリ
    print(f"\n{'─'*60}")
    print(f"  BEM 局所インピーダンス法 結果サマリ")
    print(f"{'─'*60}")
    print(f"  {'Case':<8}  {'ε_L2(cx)':>12}  {'ε_L2(mag)':>12}  {'t [s]':>8}")
    for res in results:
        eps_str = f"{res.eps_L2:.4f}"     if res.eps_L2     is not None else "  N/A"
        mag_str = f"{res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else "  N/A"
        print(f"  {res.case_label:<8}  {eps_str:>12}  {mag_str:>12}  {res.elapsed_s:>8.1f}")

    print("\n[完了]  Next: run fem_solver_local_v3.py, then postprocess_v3.py")
