"""
bem_solver_v2_single.py
=======================
2D BEM 音響シミュレーション（波数域非局所アドミタンス境界条件）
── 通常計算（M = M_FREQ_REF の単発実行）専用 ──

【bem_solver_v2.py からの分割】
  - 本ファイル        : M_FREQ_REF の単発計算 + 場/差分図 + npy/csv 出力
  - bem_solver_v2_sweep.py : M_FREQ スイープ専用（本ファイルの _run_case を import）
  - sim_config.RUN_MFREQ_SWEEP フラグはどちらも参照しない
    （single は常に単発のみ / sweep は常にスイープ）
  - 出力ファイル名は原本 bem_solver_v2.py と完全互換
  - 計算コア（影響行列・求解・誤差評価）は原本から一切変更なし

【Spyder での実行方法】
  1. sim_config.py の★ユーザー設定を確認する
  2. このファイルを F5 で実行する

【検証済みオリジナル（sampleBem3_...）との対応】
  影響行列の定義:
    G[l,m] = (k*half/4) * Σ w_i * H₀(k*r)          ← H₀ のみ（i/4 なし）
    H[l,m] = (-ik*half/4) * Σ w_i * H₁(k*r)*dr_dn  ← H₁ のみ（i/4*k なし）
  
  システム: A = 0.5*I + H + G @ (Finv @ Y @ F)
  入射音  : pd[l] = (i/4)*H₀(k*|r_l - rs|)  ← reference_solver と同一
  
  観測点: p(r) = G_src - Σ_m ( H_rm + G_rm*(B̂@p)_m )


【符号規約の監査結果 (2026-07-04, 論文 v5-0 との対応)】
  結論: 本コードは最初から「壁向き (I−Cr) 規約」で実装されており、
        論文 v5-0 (Eq.19: B = β̂₀(I−Cr)(I+Cr)⁻¹) と完全整合。
        v4-9 以前の論文の (−I+Cr) 表記が原稿側の誤りであった。
  対応関係:
    _build_B の返り値  = −diag(k⊥/k)(Cr−I)pinv(Cr+I)
                       = diag(k⊥/k)(I−Cr)(I+Cr)⁻¹
                       = Z₀ · B_paper   (論文の B は β̂₀=k⊥/(Z₀k) 基準、
                                          コードは正規化 k⊥/k 基準。
                                          Z₀ は求解系の iρck 係数側で整合)
    速度の向き: B̂p = Z₀·v_n、v_n は要素法線 n=(0,−1) 方向(壁向き)。
                _build_elements の normal = (vec[1],−vec[0])/L は
                左→右の要素列に対し (0,−1) = 流体域 Ω の外向き法線。
    受動性: 吸音境界(局所 γ=+1 等)で Re(B̂)≥0 → 壁向き規約と整合。
    検証アンカー: Case1 剛体 (B̂=0, ε=2.6%) と Case2 散乱
                  (位相敏感な干渉場が MM 参照と一致) が端到端の裏付け。

【v2 からの変更点】
  - _rel_l2 を論文式 (68) に合わせて複素圧力場の L2 誤差に変更
      εL² = ‖p − pref‖ / ‖pref‖  （複素場）
  - _rel_l2_mag を振幅ベース診断用として残存
"""

import os
import pathlib
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy import special

import sim_config as cfg
import plot_utils as pu

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "figure.dpi": 150})
CMAP_ABS  = "Reds"
CMAP_DIFF = "RdBu"


# =============================================================================
# データクラス
# =============================================================================
@dataclass
class BEMResult:
    case_label : str
    M_freq     : int
    Nb         : int
    p_obs      : np.ndarray
    obs_xx     : np.ndarray
    obs_yy     : np.ndarray
    p_ref      : Optional[np.ndarray] = None
    eps_L2     : Optional[float]      = None   # 複素場 L2（論文式68）
    eps_L2_mag : Optional[float]      = None   # 振幅ベース（診断用）
    elapsed_s  : float                = 0.0


# =============================================================================
# グリーン関数（観測点・入射音用）
# =============================================================================
def _green2d(rp, rs, k):
    """2D グリーン関数 G = (i/4)*H₀⁽¹⁾(k|rp-rs|)"""
    r = np.linalg.norm(rp - rs)
    return 0.25j * (special.j0(r*k) + 1j*special.y0(r*k))


# =============================================================================
# GL 積分（H₀, H₁ のみ返す、i/4 や half は含まない）
# =============================================================================
_GL_XI, _GL_W = np.polynomial.legendre.leggauss(6)


def _int_H0(elem, rp, k):
    """Σ w_i * H₀(k*|rp - r(ξ_i)|)  （GL 積分、[-1,1] 上）"""
    val = 0.0 + 0j
    for xi, w in zip(_GL_XI, _GL_W):
        r    = elem["mid"] + elem["axis"] * xi
        dist = np.linalg.norm(rp - r)
        val += w * (special.j0(dist*k) + 1j*special.y0(dist*k))
    return val


def _int_H1_drdn(elem, rp, k):
    """Σ w_i * H₁(k*r) * dr_dn  （GL 積分、[-1,1] 上）"""
    val = 0.0 + 0j
    n   = elem["normal"]
    for xi, w in zip(_GL_XI, _GL_W):
        r     = elem["mid"] + elem["axis"] * xi
        d     = rp - r
        dist  = np.linalg.norm(d)
        dr_dn = -np.dot(d, n) / dist
        h1    = special.j1(dist*k) + 1j*special.y1(dist*k)
        val  += w * h1 * dr_dn
    return val


# =============================================================================
# 境界要素の生成
# =============================================================================
def _build_elements(x_left, x_right, y_bc, Nb):
    xs    = np.linspace(x_left, x_right, Nb+1)
    elems = []
    for i in range(Nb):
        r1  = np.array([xs[i],     y_bc])
        r2  = np.array([xs[i+1],   y_bc])
        vec = r2 - r1
        L   = np.linalg.norm(vec)
        elems.append({
            "r1"      : r1,
            "r2"      : r2,
            "mid"     : 0.5*(r1+r2),
            "axis"    : vec / 2.0,
            "half_len": L / 2.0,
            "normal"  : np.array([vec[1], -vec[0]]) / L,
        })
    return elems


# =============================================================================
# BEM 影響行列の組み立て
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
# 波数域アドミタンス演算子
# =============================================================================
def _build_B(Cr, k, lam):
    """B = -B₀(Cr-I)pinv(Cr+I)"""
    Cr  = np.nan_to_num(Cr).astype(complex)
    M   = Cr.shape[0]
    I   = np.eye(M, dtype=complex)
    kx  = 2.0*np.pi*np.linspace(-1.0/lam, 1.0/lam, M)
    ky  = np.sqrt(k**2 - kx**2 + 0j)
    return -np.diag(ky/k) @ (Cr - I) @ np.linalg.pinv(Cr + I)


def _build_Bhat(B, mids_x, lam):
    """B̂ = F_inv B F_fwd（波数刻みを含む正しい正規化）。
    順変換 x→kx に Δx、逆変換 kx→x に Δk/2π の重みを付与。
    これによりB̂が波数サンプリング数Mに依存しなくなる(旧版は√Nbのみで
    M比例のスケール誤差があった)。"""
    M     = B.shape[0]
    Nb    = len(mids_x)
    kx    = 2.0*np.pi*np.linspace(-1.0/lam, 1.0/lam, M)
    dk    = kx[1] - kx[0]
    dx    = (mids_x[-1] - mids_x[0]) / (Nb - 1)
    F_fwd = np.exp(-1j*np.outer(kx, mids_x)) * dx           # x → kx  (M×Nb)
    F_inv = np.exp( 1j*np.outer(mids_x, kx)) * dk/(2*np.pi)  # kx → x  (Nb×M)
    return F_inv @ B @ F_fwd


# =============================================================================
# BEM 求解
# =============================================================================
def _solve_bem(elems, B_hat, rs, k):
    """A = 0.5*I + H + G @ B̂"""
    Nb   = len(elems)
    H, G = _assemble_HG(elems, k)
    pd   = np.array(
               [_green2d(el["mid"], rs, k) for el in elems], dtype=complex)

    A     = 0.5*np.eye(Nb, dtype=complex) + H + G @ B_hat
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
            half  = em["half_len"]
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
        print( "         → reference_solver_v2.py を再実行してください")
    return None


# [FIX] 論文式 (68) に合わせて複素場 L2 誤差に変更
def _rel_l2(p, p_ref):
    """
    複素圧力場の相対 L2 誤差（論文式 (68) に対応）。
    εL² = ‖p − pref‖L² / ‖pref‖L²
    """
    pc    = np.asarray(p,     dtype=np.complex128).ravel()
    rc    = np.asarray(p_ref, dtype=np.complex128).ravel()
    mask  = ~np.isnan(pc) & ~np.isnan(rc)
    denom = np.linalg.norm(rc[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pc - rc)[mask]) / denom)


# [FIX] 振幅ベース誤差は「診断用」として明示的に分離
def _rel_l2_mag(p, p_ref):
    """振幅ベースの相対 L2 誤差（診断用: ‖|p| − |pref|‖ / ‖|pref|‖）"""
    pa   = np.abs(p).ravel()
    refa = np.abs(p_ref).ravel()
    mask = ~np.isnan(pa) & ~np.isnan(refa)
    denom = np.linalg.norm(refa[mask])
    if denom == 0 or not np.any(mask):
        return float("nan")
    return float(np.linalg.norm((pa - refa)[mask]) / denom)


# =============================================================================
# 1ケース実行
# =============================================================================
def _run_case(case_label, Cr, Nb, obs_xx, obs_yy):
    t0     = time.perf_counter()
    M_freq = Cr.shape[0]
    x_l    = -cfg.REFLECTOR_LENGTH / 2.0
    x_r    =  cfg.REFLECTOR_LENGTH / 2.0
    elems  = _build_elements(x_l, x_r, cfg.Y_BC, Nb)
    mids_x = np.array([el["mid"][0] for el in elems])

    B     = _build_B(Cr, cfg.K, cfg.LAM)
    B_hat = _build_Bhat(B, mids_x, cfg.LAM)

    p_bnd, H_mat, G_mat = _solve_bem(elems, B_hat, cfg.SOURCE_POS, cfg.K)

    XX, YY   = np.meshgrid(obs_xx, obs_yy)
    obs_pts  = np.column_stack([XX.ravel(), YY.ravel()])
    p_flat   = _compute_field(elems, p_bnd, B_hat, cfg.SOURCE_POS, obs_pts, cfg.K)
    p_obs    = p_flat.reshape(XX.shape)

    p_ref_flat = _load_reference(case_label, p_flat.size)
    if p_ref_flat is None:
        print(f"  [warn] 参照解なし: {case_label}")

    # [FIX] eps_L2 = 複素場 L2（論文式68）、eps_L2_mag = 振幅ベース（診断用）
    eps     = _rel_l2(p_flat, p_ref_flat)     if p_ref_flat is not None else None
    eps_mag = _rel_l2_mag(p_flat, p_ref_flat) if p_ref_flat is not None else None

    return BEMResult(
        case_label=case_label, M_freq=M_freq, Nb=Nb,
        p_obs=p_obs, obs_xx=obs_xx, obs_yy=obs_yy,
        p_ref=p_ref_flat.reshape(XX.shape) if p_ref_flat is not None else None,
        eps_L2=eps, eps_L2_mag=eps_mag, elapsed_s=time.perf_counter()-t0,
    )


# =============================================================================
# 描画
# =============================================================================
def _plot_fields(results, save_dir):
    for res in results:
        vmax = pu.get_unified_vmax(res.case_label, res.p_obs)

        if res.p_ref is not None:
            pu.save_field_figure(
                res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="Ref",
                vmax=vmax, save_dir=save_dir)

        pu.save_field_figure(
            res.p_obs, res.obs_xx, res.obs_yy,
            case_label=res.case_label, solver="BEM",
            vmax=vmax, save_dir=save_dir,
            M_freq=res.M_freq, eps_L2=res.eps_L2)

        if res.p_ref is not None:
            pu.save_diff_figure(
                res.p_obs, res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="BEM",
                diff_vmax=vmax, save_dir=save_dir,
                eps_L2=res.eps_L2)


def _savefig(fig, fpath):
    if cfg.SAVE_FIGURES:
        os.makedirs(os.path.dirname(fpath) or ".", exist_ok=True)
        fig.savefig(fpath, bbox_inches="tight")
        print(f"  [fig] 保存 → {fpath}")


def _export_csv(res, save_dir):
    XX, YY = np.meshgrid(res.obs_xx, res.obs_yy)
    data   = np.column_stack([XX.ravel(), YY.ravel(), np.abs(res.p_obs).ravel()])
    os.makedirs(save_dir, exist_ok=True)
    fpath  = os.path.join(save_dir, f"bem_{res.case_label}_M{res.M_freq:03d}.csv")
    np.savetxt(fpath, data, delimiter=",", header="x,y,|p|", comments="", fmt="%.6e")
    print(f"  [csv] 保存 → {fpath}")


def _export_npy(res, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    stem = f"bem_{res.case_label}_M{res.M_freq:03d}"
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

    Cr_dict = {}
    for case_id in run_cases:
        label = case_names[case_id]
        path  = cfg.cr_path(label, cfg.M_FREQ_REF)
        if not pathlib.Path(path).exists():
            print(f"[warn] {path} が見つかりません（cr_builder_v2.py を先に実行してください）")
            continue
        Cr_dict[label] = np.load(path).astype(complex)
        print(f"[info] Cr 読み込み: {label}  M={cfg.M_FREQ_REF}  {path}")

    if not Cr_dict:
        raise FileNotFoundError("Cr ファイルが見つかりません。cr_builder_v2.py を先に実行してください。")

    print(f"\n{'='*55}")
    print(f"  BEM 計算  M_FREQ={cfg.M_FREQ_REF},  Nb={Nb}")
    print(f"  システム: A = 0.5*I + H + G @ B_hat")
    print(f"{'='*55}")

    results = []
    for label, Cr in Cr_dict.items():
        print(f"  {label} ...", end=" ", flush=True)
        res = _run_case(label, Cr, Nb, obs_xx, obs_yy)
        results.append(res)
        # [FIX] eps_L2 は複素場 L2（論文式68）、eps_L2_mag は振幅ベース（診断用）
        eps_str = f"ε_L2(cx)={res.eps_L2:.4f}" if res.eps_L2 is not None else "参照解なし"
        mag_str = f", ε_L2(mag)={res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else ""
        print(f"完了 ({res.elapsed_s:.1f} s,  {eps_str}{mag_str})")
        _export_csv(res, save_dir)
        _export_npy(res, save_dir)

    _plot_fields(results, save_dir)

    print("\n[完了]  M スイープは bem_solver_v2_sweep.py を実行してください。")
