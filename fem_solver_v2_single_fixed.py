"""
fem_solver_v2_single.py
=======================
2D FEM Helmholtz ソルバー（PML + 波数域非局所アドミタンス境界条件）
── 通常計算（M = M_FREQ_REF の単発実行）専用 ──

【fem_solver_v2.py からの分割】
  - 本ファイル        : M_FREQ_REF の単発計算 + 場/差分図 + npy/csv 出力
  - fem_solver_v2_sweep.py : M_FREQ スイープ専用
    （本ファイルの setup_fem_system / _run_case を import して共有）
  - 重い前処理（メッシュ読込・K/M/C 組み立て・境界ブロック検出）を
    setup_fem_system() に関数化（処理内容は原本と同一、構造のみ変更）
  - sim_config.RUN_MFREQ_SWEEP フラグはどちらも参照しない
  - 出力ファイル名は原本 fem_solver_v2.py と完全互換
  - 計算コア（_run_case）は原本から一切変更なし

【Spyder での実行方法】
  1. sim_config.py の★ユーザー設定を確認する
  2. このファイルを F5 で実行する

【原本 pml2_Cr_import.py との対応】
  このファイルは原本のロジックをほぼそのまま移植したものです。
  変数名・処理順序・行列操作はすべて原本と同一です。
  sim_config.py からパラメータを読み込む部分のみ変更しています。

【変更履歴】
  [FIX-1] _run_case 内の境界座標 x をハードコード 4.0 から
           cfg.REFLECTOR_LENGTH を使う式に修正。
           またメッシュの実際の境界節点 x 座標を利用するよう変更し、
           linspace の端点ズレを解消。
  [FIX-2] _rel_l2 を論文式 (68) に合わせて複素場 L2 誤差に変更。
           εL² = ‖p − pref‖ / ‖pref‖  （複素場）
           振幅ベース誤差は _rel_l2_mag として診断用に分離。

【p = phi について】
  FEM システム (K − k²M)p = b は Helmholtz 方程式の弱形式の直接離散化であり、
  求解変数は速度ポテンシャルではなく音圧 p そのものである。
  b[source] = 1 とすると p ≈ (i/4)H₀（2D Green 関数）となり、
  参照解と同スケールで整合する。
  したがって p = phi は正しい。
  「p = 1j*ρω*phi」は誤り（φ を 1j*ρω ≈ 11357j 倍してしまい ε ≈ 11300 になる）。

【FEM の複素 L2 誤差について】
  線形三角形要素は数値分散を持つため、振幅誤差が小さくても位相誤差が蓄積する。
  20 要素/波長では位相誤差は数 % / 波長程度で、フィールド全体で積算されると
  複素 L2 は振幅 L2 より大きくなる（Case 1: 振幅 ≈ 5%, 複素 ≈ 13% など）。
  これはコードのバグではなく、1 次要素の本質的な特性である。

【符号規約の監査結果 (2026-07-04, 論文 v5-0 との対応)】
  結論: Y = −KY(Cr−I)pinv(Cr+I) = diag(k⊥/k)(I−Cr)(I+Cr)⁻¹ は
        論文 v5-0 Eq.(21) の壁向き規約 B = B₀(I−Cr)(I+Cr)⁻¹ と整合
        (コードは Z₀ 正規化: Y = Z₀·B_paper)。
  系の対応: A = K − iρck·C − k²M は論文 Eq.(32) の
        (K − ω²M − iρωĈ) と一致 (iρω = iρck)。
        block = S_b(=IntegralN)·B̂ は Eq.(31) Ĉ_Γ = S_b B̂ に対応。
  受動性: 吸音側で Re(Y)≥0 → −iρck·C 項が減衰として作用 (e^{−iωt} 規約)。
"""

import os
import pathlib
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, LinearTriInterpolator
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import meshio

import sim_config as cfg
import plot_utils as pu

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "figure.dpi": 150})


# =============================================================================
# データクラス
# =============================================================================
@dataclass
class FEMResult:
    case_label : str
    M_freq     : int
    N_block    : int
    C_offset   : int
    p_obs      : np.ndarray
    obs_xx     : np.ndarray
    obs_yy     : np.ndarray
    p_ref      : Optional[np.ndarray] = None
    eps_L2     : Optional[float]      = None   # 複素場 L2（論文式68）
    eps_L2_mag : Optional[float]      = None   # 振幅ベース（診断用）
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
        print( "         → reference_solver_v2.py を再実行してください")
    return None


# [FIX-2] 論文式 (68) に合わせて複素場 L2 誤差に変更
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


# [FIX-2] 振幅ベース誤差は「診断用」として明示的に分離
def _rel_l2_mag(p, p_ref):
    """振幅ベースの相対 L2 誤差（診断用: ‖|p| − |pref|‖ / ‖|pref|‖）"""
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
def _run_case(case_label, Cr,
              points, triangles,
              K_mat, M_mat, C_base_csr,
              N_block, C_offset,
              obs_xx, obs_yy,
              bnd_x_refl=None):
    """
    Parameters
    ----------
    C_base_csr : scipy.sparse.csr_matrix
        ベース境界行列（CSR形式。毎回 copy() するため CSR の方が効率的）。
    bnd_x_refl : array-like or None
        反射面上の境界節点 x 座標（ソート済み）。

    [FIX-1] bnd_x_refl でメッシュ実座標を使用。
    """
    t0 = time.perf_counter()

    # ── Y の構築 ─────────────────────────────────────────────────────────
    Cr_     = np.nan_to_num(Cr, nan=0.0).astype(np.complex128)
    Nfreq   = Cr_.shape[0]
    kx      = 2 * np.pi * np.linspace(-1/cfg.LAM, 1/cfg.LAM, Nfreq)
    ky      = np.sqrt(cfg.K**2 - kx**2 + 0j)
    I_freq  = np.eye(Nfreq, dtype=np.complex128)
    KY      = np.diag(ky / cfg.K)
    Y       = -KY @ (Cr_ - I_freq) @ np.linalg.pinv(Cr_ + I_freq)

    # [FIX-1] 境界節点 x 座標の決定
    if bnd_x_refl is not None and len(bnd_x_refl) == N_block:
        x = np.sort(bnd_x_refl)
    else:
        dx = cfg.REFLECTOR_LENGTH / N_block
        x  = np.linspace(
            -cfg.REFLECTOR_LENGTH / 2.0 + dx / 2.0,
             cfg.REFLECTOR_LENGTH / 2.0 - dx / 2.0,
            N_block
        )

    frequencies = np.linspace(-1/cfg.LAM, 1/cfg.LAM, Nfreq)
    basis_matrix  = np.exp(-2j * np.pi * np.outer(frequencies, x))
    # [正規化修正] 連続フーリエ対の正しい重みを使う。
    #   順変換 F (x→f) には空間刻み Δx、逆変換 Finv (f→x) には周波数刻み Δf。
    #   これにより block = IntegralN @ Finv @ Y @ F のスケールが
    #   波数サンプリング数 Nfreq(=M) に依存しなくなる。
    #   旧 √N_block 正規化は M を増やすと block が M に比例して過大になり、
    #   M=35 でのみ偶然妥当だった(M を上げると Case2 が破綻)。
    #   物理正規化なら M=35 で旧版とほぼ一致しつつ、M を増やして高精度化できる。
    dx_b = (x[-1] - x[0]) / (len(x) - 1) if len(x) > 1 else 1.0
    df_b = frequencies[1] - frequencies[0] if Nfreq > 1 else 1.0
    F    = basis_matrix * dx_b              # x → f  (Δx 重み)
    Finv = basis_matrix.conj().T * df_b     # f → x  (Δf 重み)

    # ── C 行列の上書き ────────────────────────────────────────────────────
    # CSR 形式を lil に戻してブロック代入し、再度 CSR へ変換
    C = C_base_csr.tolil()

    IntegralN = C[0:N_block, 0:N_block]
    block     = np.array((IntegralN @ Finv) @ Y @ F)

    C[C_offset : C_offset+N_block,
      C_offset : C_offset+N_block] = block

    # ── システム方程式 ────────────────────────────────────────────────────
    C_csr = C.tocsr()
    A = K_mat - 1j * cfg.K * cfg.RHO * cfg.C * C_csr - (cfg.K**2) * M_mat

    # ── 音源 ─────────────────────────────────────────────────────────────
    num_nodes  = points.shape[0]
    b          = np.zeros(num_nodes, dtype=np.complex128)
    source_idx = np.argmin(np.linalg.norm(points - cfg.SOURCE_POS, axis=1))
    b[source_idx] = 1.0

    # ── 求解 ─────────────────────────────────────────────────────────────
    phi = spsolve(A.tocsr(), b)

    # p = phi の根拠:
    #   FEM は (K − k²M)p = b（b = 単位節点荷重）を解いており、
    #   解は p ≈ (i/4)H₀ = 参照解と同スケール。
    #   「p = 1j*ρω*phi」は誤り（ρω ≈ 11357 倍になり ε ≈ 11300 になる）。
    p = phi

    # ── 観測格子へ補間 ────────────────────────────────────────────────────
    XX, YY = np.meshgrid(obs_xx, obs_yy)
    triang = Triangulation(points[:,0], points[:,1], triangles)
    interp_re = LinearTriInterpolator(triang, np.real(p))
    interp_im = LinearTriInterpolator(triang, np.imag(p))
    p_obs  = np.array(interp_re(XX, YY)) + 1j * np.array(interp_im(XX, YY))

    elapsed = time.perf_counter() - t0
    p_ref   = _load_reference(case_label, p_obs.shape)
    if p_ref is None:
        print(f"  [warn] 参照解なし: {case_label}  期待 shape={p_obs.shape}")

    eps     = _rel_l2(p_obs, p_ref)     if p_ref is not None else None
    eps_mag = _rel_l2_mag(p_obs, p_ref) if p_ref is not None else None

    return FEMResult(
        case_label=case_label, M_freq=Nfreq,
        N_block=N_block, C_offset=C_offset,
        p_obs=p_obs, obs_xx=obs_xx, obs_yy=obs_yy,
        p_ref=p_ref, eps_L2=eps, eps_L2_mag=eps_mag, elapsed_s=elapsed,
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
            case_label=res.case_label, solver="FEM",
            vmax=vmax, save_dir=save_dir,
            M_freq=res.M_freq, eps_L2=res.eps_L2)

        if res.p_ref is not None:
            pu.save_diff_figure(
                res.p_obs, res.p_ref, res.obs_xx, res.obs_yy,
                case_label=res.case_label, solver="FEM",
                diff_vmax=vmax, save_dir=save_dir,
                eps_L2=res.eps_L2)


def _export_csv(res, save_dir):
    XX, YY = np.meshgrid(res.obs_xx, res.obs_yy)
    data   = np.column_stack([XX.ravel(), YY.ravel(), np.abs(res.p_obs).ravel()])
    os.makedirs(save_dir, exist_ok=True)
    fpath  = os.path.join(save_dir, f"fem_{res.case_label}_M{res.M_freq:03d}.csv")
    np.savetxt(fpath, data, delimiter=",", header="x,y,|p|", comments="", fmt="%.6e")
    print(f"  [csv] 保存 → {fpath}")


def _export_npy(res, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    stem = f"fem_{res.case_label}_M{res.M_freq:03d}"
    np.save(os.path.join(save_dir, f"{stem}_pobs.npy"), res.p_obs)
    if res.p_ref is not None:
        np.save(os.path.join(save_dir, f"{stem}_pref.npy"), res.p_ref)
    print(f"  [npy] 保存 → {stem}_pobs.npy")


# =============================================================================
# 共有前処理（single / sweep 両ランナーから呼ばれる）
# =============================================================================
def setup_fem_system():
    """メッシュ読み込み → PML 付き K/M 組み立て → 境界 C 組み立て →
    反射体ブロック (N_block, C_offset, bnd_x_refl) 検出。

    重い前処理（数分）を single / sweep 両ランナーで共有するための関数。
    処理内容は原本 fem_solver_v2.py の main 前半と同一。

    Returns
    -------
    dict : points, triangles, K_csr, M_csr, C_base_csr,
           N_block, C_offset, bnd_x_refl, num_nodes
    """
    # ── 1. メッシュ読み込み ────────────────────────────────────────────────
    if not pathlib.Path(cfg.MESH_PATH).exists():
        raise FileNotFoundError(f"メッシュが見つかりません: {cfg.MESH_PATH}")
    mesh      = meshio.read(cfg.MESH_PATH)
    points    = mesh.points[:, :2].copy()
    triangles = mesh.cells_dict["triangle"]
    num_nodes = points.shape[0]
    print(f"[info] 節点数={num_nodes}, 要素数={len(triangles)}")

    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    # ── 2. PML 伸長係数 ────────────────────────────────────────────────────
    def s_factor(coord, lo, hi, k, t, sm=50.0, left=True, right=True):
        s = 0.0
        if left  and coord < lo + t:
            s += sm * ((lo + t - coord) / t)**2
        if right and coord > hi - t:
            s += sm * ((coord - (hi - t)) / t)**2
        return 1.0 + 1j * s / k

    # ── 3. K, M の組み立て ─────────────────────────────────────────────────
    print("[info] K, M 組み立て中 ...", end=" ", flush=True)
    t0 = time.perf_counter()

    K_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)
    M_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)

    for tri in triangles:
        idx    = tri
        coords = points[idx]
        x_c, y_c = coords.mean(axis=0)

        s_x = s_factor(x_c, x_min, x_max, cfg.K, cfg.PML_THICKNESS,
                       left=True, right=True)
        s_y = s_factor(y_c, y_min, y_max, cfg.K, cfg.PML_THICKNESS,
                       left=False, right=True)
        s    = s_x * s_y

        area = 0.5 * abs(np.linalg.det([
            [1, coords[0,0], coords[0,1]],
            [1, coords[1,0], coords[1,1]],
            [1, coords[2,0], coords[2,1]],
        ]))
        grad = np.array([
            [coords[1,1]-coords[2,1], coords[2,1]-coords[0,1], coords[0,1]-coords[1,1]],
            [coords[2,0]-coords[1,0], coords[0,0]-coords[2,0], coords[1,0]-coords[0,0]],
        ]) / (2 * area)

        Ke = (grad.T @ grad) * area / s
        Me = (area / 12.0) * (np.ones((3,3)) + np.eye(3))

        for i in range(3):
            for j in range(3):
                K_lil[idx[i], idx[j]] += Ke[i, j]
                M_lil[idx[i], idx[j]] += Me[i, j]

    # CSR に変換して保持（以降の演算を高速化）
    K_csr = K_lil.tocsr()
    M_csr = M_lil.tocsr()
    del K_lil, M_lil
    print(f"完了 ({time.perf_counter()-t0:.1f} s)")

    # ── 3-2. C の組み立て ──────────────────────────────────────────────────
    print("[info] C 組み立て中 ...", end=" ", flush=True)
    R1         = 0.0
    admittance = -(R1-1) / ((R1+1) * cfg.RHO * cfg.C)
    tol        = cfg.Y_TOL
    y_bc       = cfg.Y_BC

    boundary_nodes = np.where(np.abs(points[:, 1] - y_bc) < tol)[0]
    bnd_set        = set(boundary_nodes.tolist())

    edges = []
    for tri in triangles:
        for e in [(0,1),(1,2),(2,0)]:
            n1, n2 = int(tri[e[0]]), int(tri[e[1]])
            if n1 in bnd_set and n2 in bnd_set:
                edges.append(tuple(sorted((n1, n2))))
    edges = list(set(edges))

    C_base_lil = lil_matrix((num_nodes, num_nodes), dtype=np.complex128)
    for n1, n2 in edges:
        length   = np.linalg.norm(points[n2] - points[n1])
        Ce_local = (length/6.0) * np.array([[2,1],[1,2]], dtype=np.complex128) * admittance
        C_base_lil[n1, n1] += Ce_local[0, 0]
        C_base_lil[n1, n2] += Ce_local[0, 1]
        C_base_lil[n2, n1] += Ce_local[1, 0]
        C_base_lil[n2, n2] += Ce_local[1, 1]

    # CSR に変換して保持（copy() が高速になる）
    C_base_csr = C_base_lil.tocsr()
    del C_base_lil
    print(f"完了  (admittance={admittance:.4e})")

    # ── N_block, C_offset, bnd_x_refl をメッシュから自動算出 ──────────────
    x_l   = -cfg.REFLECTOR_LENGTH / 2.0
    x_r   =  cfg.REFLECTOR_LENGTH / 2.0
    bnd_x = points[boundary_nodes, 0]

    refl_mask   = (bnd_x >= x_l - tol) & (bnd_x <= x_r + tol)
    bnd_x_refl  = np.sort(bnd_x[refl_mask])   # [FIX-1] 実際の節点 x 座標
    N_block     = len(bnd_x_refl)
    C_offset    = int(np.sum(bnd_x < x_l - tol))

    print(f"[info] 境界節点数: {len(boundary_nodes)}")
    print(f"[info] N_block={N_block}  （原本の N=401 に対応）")
    print(f"[info] C_offset={C_offset} （原本の 100 に対応）")

    return dict(points=points, triangles=triangles,
                K_csr=K_csr, M_csr=M_csr, C_base_csr=C_base_csr,
                N_block=N_block, C_offset=C_offset,
                bnd_x_refl=bnd_x_refl, num_nodes=num_nodes)


# =============================================================================
# エントリーポイント（F5 で直接実行）
# =============================================================================
if __name__ == "__main__":

    run_cases      = cfg.RUN_CASES
    save_dir       = cfg.OUTPUT_DIR
    obs_xx, obs_yy = cfg.OBS_X, cfg.OBS_Y
    case_names     = {1: "case1", 2: "case2"}

    fem = setup_fem_system()
    points, triangles        = fem["points"], fem["triangles"]
    K_csr, M_csr, C_base_csr = fem["K_csr"], fem["M_csr"], fem["C_base_csr"]
    N_block, C_offset        = fem["N_block"], fem["C_offset"]
    bnd_x_refl               = fem["bnd_x_refl"]

    # ── Cr 読み込み ─────────────────────────────────────────────────────────
    Cr_dict = {}
    for case_id in run_cases:
        label = case_names[case_id]
        path  = cfg.cr_path(label, cfg.M_FREQ_REF)
        if not pathlib.Path(path).exists():
            print(f"[warn] {path} が見つかりません（cr_builder_v2.py を先に実行してください）")
            continue
        Cr_dict[label] = np.load(path).astype(np.complex128)
        print(f"[info] Cr 読み込み: {label}  M={cfg.M_FREQ_REF}  {path}")

    if not Cr_dict:
        raise FileNotFoundError("Cr ファイルが見つかりません。cr_builder_v2.py を先に実行してください。")

    print(f"\n{'='*60}")
    print(f"  FEM 計算  M_FREQ={cfg.M_FREQ_REF}")
    print(f"  p = phi  （直接圧力解、スケール = (i/4)H₀ と整合）")
    print(f"  C 上書き: C[0:{N_block},0:{N_block}] → "
          f"C[{C_offset}:{C_offset+N_block}, {C_offset}:{C_offset+N_block}]")
    print(f"  システム: A = K - i*k*rho*c*C - k²*M")
    print(f"{'='*60}")

    results = []
    for label, Cr in Cr_dict.items():
        print(f"  {label} ...", end=" ", flush=True)
        res = _run_case(label, Cr,
                        points, triangles,
                        K_csr, M_csr, C_base_csr,
                        N_block, C_offset,
                        obs_xx, obs_yy,
                        bnd_x_refl=bnd_x_refl)
        results.append(res)
        eps_str = f"ε_L2(cx)={res.eps_L2:.4f}" if res.eps_L2 is not None else "参照解なし"
        mag_str = f", ε_L2(mag)={res.eps_L2_mag:.4f}" if res.eps_L2_mag is not None else ""
        print(f"完了 ({res.elapsed_s:.1f} s,  {eps_str}{mag_str})")
        _export_csv(res, save_dir)
        _export_npy(res, save_dir)

    _plot_fields(results, save_dir)

    print("\n[完了]  M スイープは fem_solver_v2_sweep.py を実行してください。")
