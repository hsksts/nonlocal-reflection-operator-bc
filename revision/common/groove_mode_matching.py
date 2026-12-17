# -*- coding: utf-8 -*-
"""
groove_mode_matching.py
=======================
底が閉じた剛な周期溝（矩形溝の周期列）の波数領域音響反射係数行列 C_r を
モードマッチングで求め、C_r 単体の妥当性を確認するスクリプト（査読対応 Case 3 候補・段階1）。
Mode-matching reflection operator for a periodic array of rigid closed-bottom
rectangular grooves, with self-checks (energy conservation, truncation
convergence, reciprocity, depth sweep).

時間規約 / time convention : exp(-i omega t)
座標 / coordinates          : x_Gamma = x（接線方向）, x_perp = y（上向き法線）。参照面 Γ は y = 0（溝の上面）
構造 / geometry             : 周期 T、溝幅 w（0 < x < w が溝）、溝深さ h（底は y = -h、全面剛）

上半空間 / upper half-space (y > 0):
    p = exp(i(k_G0 x - k_p0 y)) + sum_n R_n exp(i(k_Gn x + k_pn y)),
    k_Gn = k_G0 + 2 pi n / T,  k_pn = sqrt(k^2 - k_Gn^2)（エバネッセント次数は +i の減衰枝）
溝内 / inside groove (-h < y < 0, 0 < x < w):
    p = sum_m A_m cos(m pi x / w) cos(q_m (y + h)),  q_m = sqrt(k^2 - (m pi / w)^2)
y = 0 で音圧（溝開口上）と法線方向粒子速度（1周期全体、剛部は 0）を整合させる。

実行 / run:  python groove_mode_matching.py
出力 / output: 同じフォルダに図（PNG）と数値（CSV, NPY）
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 条件（投稿原稿の Case 2 と同じ媒質・周波数・周期）/ conditions
# ---------------------------------------------------------------------------
C0 = 343.5          # 音速 [m/s]
FREQ = 1500.0       # 周波数 [Hz]
K = 2 * np.pi * FREQ / C0
LAM = C0 / FREQ
T = 0.20            # 周期 [m]
W = 0.10            # 溝幅 [m]
H_REF = 0.02        # 採用候補の溝深さ [m]（0.03 m は (I + C_r) が特異に近いため不採用）
N_FLOQ = 20         # Floquet 次数の打ち切り（-N..N）
M_GRV = 12          # 溝内モード数（0..M_GRV-1）
OUT = os.path.dirname(os.path.abspath(__file__))


def k_perp(kg, k):
    """法線方向波数 k_perp。伝搬: 実数、エバネッセント: +i*sqrt(kg^2-k^2)（上方へ減衰）"""
    kg = np.asarray(kg, dtype=float)
    return np.where(k**2 >= kg**2, np.sqrt(np.maximum(k**2 - kg**2, 0.0)) + 0j,
                    1j * np.sqrt(np.maximum(kg**2 - k**2, 0.0)))


def overlap(kg, m, w):
    """I_{m n} = int_0^w exp(i kg_n x) cos(m pi x / w) dx（解析式、特異点は極限値）"""
    kg = np.asarray(kg, dtype=float)[None, :]
    mm = (np.asarray(m, dtype=float) * np.pi / w)[:, None]

    def half(s):  # int_0^w exp(i s x) dx
        out = np.full(s.shape, w, dtype=complex)
        nz = np.abs(s) > 1e-12
        out[nz] = (np.exp(1j * s[nz] * w) - 1.0) / (1j * s[nz])
        return out
    return 0.5 * (half(kg + mm) + half(kg - mm))


def groove_mm(kg0, k, T, w, h, N=N_FLOQ, Mg=M_GRV):
    """
    平面波 1 本の入射に対する反射 Floquet 係数を返す。
    戻り値: R (2N+1,), kgn (2N+1,), kpn (2N+1,)
    """
    n = np.arange(-N, N + 1)
    kgn = kg0 + 2 * np.pi * n / T
    kpn = k_perp(kgn, k)
    m = np.arange(Mg)
    qm = np.sqrt(k**2 - (m * np.pi / w)**2 + 0j)
    eps = np.where(m == 0, 1.0, 0.5)
    I = overlap(kgn, m, w)                     # (Mg, 2N+1)
    J = np.conj(I).T                           # (2N+1, Mg)
    D = qm * np.tan(qm * h) / (w * eps)        # 溝内モードの入力アドミタンス相当
    G = (1j / T) * (J * D[None, :]) @ I / kpn[:, None]
    e0 = np.zeros(2 * N + 1, dtype=complex)
    e0[N] = 1.0
    R = np.linalg.solve(np.eye(2 * N + 1) - G, (np.eye(2 * N + 1) + G) @ e0)
    return R, kgn, kpn


def energy_balance(R, kpn):
    """伝搬次数の法線方向パワーの和 / 入射パワー（損失なしなら 1）"""
    prop = np.abs(kpn.imag) < 1e-12
    N = (len(R) - 1) // 2
    return float(np.sum(kpn[prop].real * np.abs(R[prop])**2) / kpn[N].real)


def build_Cr(k, T, w, h, Mbin):
    """
    C_r[出射 bin, 入射 bin]。cr_builder_v2.py と同じ規則
    （一様格子 [-k, k]、最近傍 bin、重複時は絶対値が大きい方）。
    """
    grid = np.linspace(-k, k, Mbin)
    Cr = np.zeros((Mbin, Mbin), dtype=complex)
    for col, kg0 in enumerate(grid):
        kg0c = np.clip(kg0, -k * (1 - 1e-9), k * (1 - 1e-9))  # かすめ入射ちょうどを避ける
        R, kgn, kpn = groove_mm(kg0c, k, T, w, h)
        for Rn, kg in zip(R, kgn):
            if abs(kg) > k * (1 + 1e-6):
                continue
            row = int(np.argmin(np.abs(grid - kg)))
            if abs(Rn) > abs(Cr[row, col]):
                Cr[row, col] = Rn
    return Cr, grid


def main():
    th = np.radians(np.linspace(-89, 89, 357))
    kg_in = K * np.sin(th)
    rows = []

    # (1) エネルギー保存 / energy conservation
    eb = np.array([energy_balance(*groove_mm(kg, K, T, W, H_REF)[::2]) for kg in kg_in])
    # (2) 打ち切り収束 / truncation convergence（基準: N=60, Mg=40）
    test_kg = K * np.sin(np.radians([0.0, 20.0, 45.0, 70.0]))
    ref = [groove_mm(kg, K, T, W, H_REF, 60, 40)[0][60 - 1:60 + 2] for kg in test_kg]
    Ns = [2, 3, 5, 8, 12, 20, 30]
    conv = []
    for N in Ns:
        Mg = max(2, int(round(N * 2 * W / T)) + 2)
        err = max(np.max(np.abs(groove_mm(kg, K, T, W, H_REF, N, Mg)[0][N - 1:N + 2] - r))
                  for kg, r in zip(test_kg, ref))
        conv.append(err)
    # (3) 相反性 / reciprocity: k_p(out) R(in->out) = k_p(in) R(-out -> -in)
    rec = []
    for deg in [20.0, 45.0, 70.0]:
        kg0 = K * np.sin(np.radians(deg))
        R, kgn, kpn = groove_mm(kg0, K, T, W, H_REF)
        for n in (-1, 1):
            j = N_FLOQ + n
            if abs(kpn[j].imag) > 0:
                continue
            R2, kgn2, kpn2 = groove_mm(-kgn[j], K, T, W, H_REF)
            lhs = kpn[j] * R[j]
            rhs = kpn[N_FLOQ] * R2[N_FLOQ + n]
            rec.append(abs(lhs - rhs) / abs(lhs))
    # (4) 極限 h -> 0 で剛平面 / rigid limit
    R0 = groove_mm(K * np.sin(np.radians(30.0)), K, T, W, 1e-9)[0]
    rigid_err = abs(R0[N_FLOQ] - 1.0) + np.sum(np.abs(np.delete(R0, N_FLOQ)))

    # (5) 溝深さの掃引 / depth sweep（(I + C_r) の可逆性）
    Mbin = 200
    hs = np.linspace(0.005, 0.12, 47)
    smin, smin_in, n2 = [], [], []
    for h in hs:
        Cr, grid = build_Cr(K, T, W, h, Mbin)
        s = np.linalg.svd(np.eye(Mbin) + Cr, compute_uv=False)
        smin.append(s[-1])                       # 全 bin（両端のかすめ入射 bin を含む）
        s_in = np.linalg.svd(np.eye(Mbin - 2) + Cr[1:-1, 1:-1], compute_uv=False)
        smin_in.append(s_in[-1])                 # 両端のかすめ入射 bin を除外
        n2.append(np.linalg.norm(Cr, 2))
    Cr, grid = build_Cr(K, T, W, H_REF, Mbin)
    np.save(os.path.join(OUT, f"Cr_case3_groove_h{int(H_REF*1000):03d}mm_M{Mbin}.npy"), Cr)
    s_ref = np.linalg.svd(np.eye(Mbin) + Cr, compute_uv=False)
    kp = np.sqrt(np.maximum(K**2 - grid**2, 0))
    sel = slice(1, -1)   # 両端（かすめ入射 bin）を除外
    Wd = np.sqrt(kp[sel] / K)
    nP = np.linalg.norm((Wd[:, None] * Cr[sel, sel]) / Wd[None, :], 2)

    # ---- 図 / figures ----
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    a = ax[0, 0]
    xs = np.array([0, 0, .05, .05, .15, .15, .25, .25, .35, .35, .45, .45, .5, .5, 0])
    ys = np.array([-.06, 0, 0, -H_REF, -H_REF, 0, 0, -H_REF, -H_REF, 0, 0, -H_REF, -H_REF, -.06, -.06])
    a.fill(xs, ys, color="0.75", ec="k", lw=0.8)
    a.axhline(0, color="C0", ls="--", lw=0.8)
    a.text(0.5, 0.004, "reference plane $\\Gamma$", ha="right", color="C0")
    a.annotate("", xy=(0.25, 0.025), xytext=(0.05, 0.025), arrowprops=dict(arrowstyle="<->"))
    a.text(0.15, 0.03, f"T = {T} m", ha="center")
    a.text(0.10, -H_REF / 2, f"w = {W} m\nh = {H_REF} m", ha="center", va="center", fontsize=8)
    a.set_xlim(0, 0.5); a.set_ylim(-0.07, 0.06); a.set_aspect("equal")
    a.set_title("(a) Geometry (rigid everywhere, closed bottom)"); a.set_xlabel("x [m]"); a.set_ylabel("y [m]")

    a = ax[0, 1]
    im = a.imshow(np.abs(Cr), extent=[-K, K, K, -K], cmap="Reds", vmin=0, vmax=1.2)
    plt.colorbar(im, ax=a, fraction=0.046, label="$|C_r|$")
    a.set_xlabel("incident $k_\\Gamma'$ [rad/m]"); a.set_ylabel("reflected $k_\\Gamma$ [rad/m]")
    a.set_title(f"(b) $|C_r|$, f = {FREQ:.0f} Hz, M = {Mbin}")

    a = ax[0, 2]
    Rall = np.array([groove_mm(kg, K, T, W, H_REF)[0][N_FLOQ - 1:N_FLOQ + 2] for kg in kg_in])
    kpall = np.array([groove_mm(kg, K, T, W, H_REF)[2][N_FLOQ - 1:N_FLOQ + 2] for kg in kg_in])
    for j, (lab, ls) in enumerate(zip(["n = -1", "n = 0", "n = +1"], ["--", "-", ":"])):
        eff = np.where(np.abs(kpall[:, j].imag) < 1e-12,
                       kpall[:, j].real * np.abs(Rall[:, j])**2 / kpall[:, 1].real, np.nan)
        a.plot(np.degrees(th), eff, ls, label=lab)
    a.set_xlabel("incidence angle [deg]"); a.set_ylabel("reflected power fraction")
    a.set_title("(c) Power carried by each propagating order"); a.legend(); a.grid(alpha=0.3)

    a = ax[1, 0]
    a.semilogy(np.degrees(th), np.abs(eb - 1) + 1e-17)
    a.set_xlabel("incidence angle [deg]"); a.set_ylabel("|sum of reflected power / incident - 1|")
    a.set_title("(d) Energy conservation error"); a.grid(alpha=0.3, which="both")

    a = ax[1, 1]
    a.loglog(Ns, conv, "o-")
    a.set_xlabel("Floquet truncation N"); a.set_ylabel("max |R_n - R_n(ref)|, n = -1, 0, 1")
    a.set_title("(e) Truncation convergence (ref: N = 60)"); a.grid(alpha=0.3, which="both")

    a = ax[1, 2]
    a.semilogy(hs / LAM, smin_in, label="$\\sigma_{\\min}(I + C_r)$, grazing bins excluded")
    a.semilogy(hs / LAM, smin, ":", label="$\\sigma_{\\min}(I + C_r)$, all bins")
    a.semilogy(hs / LAM, n2, "--", label="$\\|C_r\\|_2$")
    a.axvline(H_REF / LAM, color="C3", lw=0.8); a.text(H_REF / LAM, 2.5, " h chosen", color="C3")
    a.axvline(0.25, color="gray", ls=":", lw=0.8); a.text(0.25, 2.5, " $\\lambda/4$", color="gray")
    a.set_xlabel("groove depth h / $\\lambda$"); a.set_title("(f) Depth sweep: invertibility of $I + C_r$")
    a.legend(loc="lower left"); a.grid(alpha=0.3, which="both")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "case3_groove_step1_checks.png"))

    # ---- 数値の保存 / numbers ----
    with open(os.path.join(OUT, "case3_groove_step1_summary.csv"), "w") as f:
        f.write("item,value\n")
        f.write(f"freq_Hz,{FREQ}\nT_m,{T}\nw_m,{W}\nh_m,{H_REF}\nh_over_lambda,{H_REF/LAM:.4f}\n")
        f.write(f"energy_error_max,{np.max(np.abs(eb-1)):.3e}\n")
        f.write(f"reciprocity_rel_error_max,{max(rec):.3e}\n")
        f.write(f"rigid_limit_error,{rigid_err:.3e}\n")
        for N, e in zip(Ns, conv):
            f.write(f"trunc_error_N{N},{e:.3e}\n")
        f.write(f"sigma_min_I_plus_Cr_M{Mbin},{s_ref[-1]:.4f}\n")
        f.write(f"norm2_Cr_M{Mbin},{np.linalg.norm(Cr,2):.4f}\n")
        f.write(f"power_weighted_norm_Cr_M{Mbin},{nP:.4f}\n")
        s_in_ref = np.linalg.svd(np.eye(Mbin - 2) + Cr[1:-1, 1:-1], compute_uv=False)
        f.write(f"sigma_min_I_plus_Cr_grazing_bins_excluded,{s_in_ref[-1]:.4f}\n")
        bmat = np.diag(kp / K) @ (np.eye(Mbin) - Cr) @ np.linalg.pinv(np.eye(Mbin) + Cr)
        f.write(f"norm2_Z0_B,{np.linalg.norm(bmat, 2):.4f}\n")
        f.write(f"min_sigma_min_excl_over_depth,{min(smin_in):.4e}\n")
        f.write(f"depth_of_min_sigma_excl_m,{hs[int(np.argmin(smin_in))]:.4f}\n")
    np.savetxt(os.path.join(OUT, "case3_groove_depth_sweep.csv"),
               np.c_[hs, hs / LAM, smin, smin_in, n2], delimiter=",",
               header="h_m,h_over_lambda,sigma_min_all_bins,sigma_min_grazing_excluded,norm2_Cr", comments="")
    print(open(os.path.join(OUT, "case3_groove_step1_summary.csv")).read())


if __name__ == "__main__":
    main()
