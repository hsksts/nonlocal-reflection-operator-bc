"""
local_impedance.py
==================
局所周期インピーダンス γ(x) の定義と評価
(BEM/FEM 通常メッシュ法用、Cr 法の比較ベースライン)

【物理モデル】
  Robin 型境界条件:
      ∂p/∂n + i·k·γ(x)·p = 0   on  y = y_bc
  ここで γ(x) は正規化アドミタンス（γ = ρc·Y_SI, 無次元）。

  Case 1 (specular reflector): γ(x) ≡ 0 （剛体平面）
  Case 2 (periodic-slit reflector, 左右反転規約):
      (-x) mod T < a·T          → γ = γ_closed   (デフォルト 0, 剛体閉口部)
      a·T ≦ (-x) mod T < T      → γ = γ_open     (デフォルト 1, 開口特性アドミタンス)
      ※ x を反転してから modulo を取るのは、cr_builder_v2.py の
         モードマッチング展開と周期位相を一致させるため。

【cr_builder_v2.py との対応】
  cr_builder の mode matching では γ_open = cos(θ_inc) と角度依存にしているが、
  局所モデル（このモジュール）では γ_open は角度非依存の定数とする。
  これが「通常の手続きでメッシュを切って，あらかじめ局所アドミタンスを
  与えて解く」アプローチに相当する。

【積分の精度】
  境界要素 (BEM) や境界エッジ (FEM) が γ(x) のステップを跨ぐ場合、
  単純な中点評価では誤差が出る。本モジュールでは Gauss-Legendre 求積を
  提供し、必要に応じてエッジ上で ∫γ(x)·N_i(x)·N_j(x) dl を高精度に評価する。
"""

import numpy as np

# Gauss-Legendre 求積点（[-1, 1] 上）
_GL5_XI, _GL5_W = np.polynomial.legendre.leggauss(5)


# =============================================================================
# γ(x) の評価
# =============================================================================
def gamma_specular(x):
    """
    Case 1: 剛体平面境界。γ(x) ≡ 0。

    Parameters
    ----------
    x : float or array_like
        境界上の x 座標 [m]

    Returns
    -------
    gamma : complex ndarray
        x と同 shape の 0 配列（dtype=complex）
    """
    x_arr = np.atleast_1d(x).astype(float)
    return np.zeros_like(x_arr, dtype=complex)


def gamma_periodic_slit(x, T, a,
                         gamma_closed=0.0+0.0j,
                         gamma_open=1.0+0.0j):
    """
    Case 2: 周期スリット境界の局所アドミタンス γ(x)。

    【座標系について】
      cr_builder_v2.py のモードマッチング展開と周期位相を一致させるため、
      x を反転してから modulo を取る:
          x_mod = (-x) mod T
      これによりローカル法 BEM/FEM の音場が Cr 法の音場と左右整合する。

    Parameters
    ----------
    x : float or array_like
        境界上の x 座標 [m]
    T : float
        境界の周期 [m]
    a : float
        閉口部の比率 (0 < a < 1)。cr_builder_v2.py の A_SLIT と同じ定義。
        a = 0.5 なら閉口部 50%, 開口部 50%。
    gamma_closed : complex
        閉口部の正規化アドミタンス（デフォルト 0: 剛体）
    gamma_open : complex
        開口部の正規化アドミタンス（デフォルト 1: 特性アドミタンス）
        モードマッチングの γ_open = cos(θ_inc) と異なり、角度非依存の定数。

    Returns
    -------
    gamma : complex ndarray, shape = x.shape
    """
    x_arr = np.atleast_1d(x).astype(float)
    # cr_builder の周期構造と整合させるため x を反転（左右反転）
    x_mod = np.mod(-x_arr, T)
    is_closed = x_mod < a * T
    gamma = np.where(is_closed, gamma_closed, gamma_open).astype(complex)
    return gamma


def gamma_case(case_label, x, T_slit, a_slit,
                gamma_open=1.0+0.0j, gamma_closed=0.0+0.0j):
    """
    ケース名に応じて γ(x) を返すディスパッチャ。

    Parameters
    ----------
    case_label : str
        "case1" (specular) または "case2" (periodic slit)
    x : array_like
        境界上の x 座標
    T_slit, a_slit : float
        Case 2 のスリット周期・閉口率（Case 1 では無視）
    gamma_open, gamma_closed : complex
        Case 2 の開口部・閉口部アドミタンス（Case 1 では無視）

    Returns
    -------
    gamma : complex ndarray
    """
    if case_label == "case1":
        return gamma_specular(x)
    elif case_label == "case2":
        return gamma_periodic_slit(x, T_slit, a_slit,
                                    gamma_closed=gamma_closed,
                                    gamma_open=gamma_open)
    else:
        raise ValueError(f"Unknown case label: {case_label}")


# =============================================================================
# 角度依存チューン版 (γ_open(x) = cos θ_inc(x))
# =============================================================================
def gamma_periodic_slit_angle_tuned(x, T, a, source_pos, y_bc,
                                      gamma_closed=0.0+0.0j):
    """
    Case 2 の局所アドミタンスを「点音源-反射体点の幾何入射角」でチューン:

        cos θ_inc(x) = |y_bc - ys| / sqrt((x - xs)^2 + (y_bc - ys)^2)
        γ_open(x)    = cos θ_inc(x)
        γ_closed(x)  = 0   (剛体, 変わらず)

    これは cr_builder の γ_open(kx) = cos θ_inc(kx) を **空間ドメインに
    射影** したもの。幾何音響近似 (定常位相近似) で Cr 法と一致する。

    【参照解 (mode-matching) / Cr 法との関係】
      Cr 法 : γ_open(kx) = cos θ_inc(kx) を波数ドメインで非局所 BC として
              一度設定すれば、音源位置・周波数依存性すべてを kx 線形演算で
              自動処理する。
      本関数: 角度依存性を空間関数 γ_open(x) に陽に書き下す。**音源位置
              source_pos と境界 y_bc を引数として必要とする**。音源が
              動くたび・周波数が変わるたびに γ_open(x) を再計算する
              必要があり、複数音源の重ね合わせも自明ではない。

    Parameters
    ----------
    x : array_like
        境界上の x 座標 [m]
    T, a : float
        スリット周期と閉口率
    source_pos : (float, float)
        点音源位置 (xs, ys) [m]
    y_bc : float
        反射体境界の y 座標 [m]
    gamma_closed : complex
        閉口部のアドミタンス（デフォルト 0: 剛体）

    Returns
    -------
    gamma : complex ndarray, shape = x.shape
    """
    x_arr = np.atleast_1d(x).astype(float)
    xs, ys = float(source_pos[0]), float(source_pos[1])

    # 各 x での幾何入射角 cos θ_inc(x)
    dy = y_bc - ys
    dx = x_arr - xs
    cos_theta = np.abs(dy) / np.sqrt(dx**2 + dy**2)

    # 開口部のみ角度依存、閉口部は剛体 (gamma_periodic_slit と同じ周期判定)
    x_mod = np.mod(-x_arr, T)
    is_closed = x_mod < a * T

    gamma = np.where(is_closed,
                      gamma_closed,
                      cos_theta.astype(complex)).astype(complex)
    return gamma


def gamma_case_angle_tuned(case_label, x, T_slit, a_slit,
                            source_pos, y_bc,
                            gamma_closed=0.0+0.0j):
    """
    角度依存チューン版のディスパッチャ。

    Case 1 (specular) は γ ≡ 0 で変わらない (Case 1 では角度依存性は無関係)。
    Case 2 は gamma_periodic_slit_angle_tuned に委譲。

    Parameters
    ----------
    case_label : str
    x : array_like
    T_slit, a_slit : float
    source_pos : (float, float)
        点音源位置
    y_bc : float
        反射体 y 座標
    gamma_closed : complex
    """
    if case_label == "case1":
        return gamma_specular(x)
    elif case_label == "case2":
        return gamma_periodic_slit_angle_tuned(
            x, T_slit, a_slit, source_pos, y_bc,
            gamma_closed=gamma_closed)
    else:
        raise ValueError(f"Unknown case label: {case_label}")


# =============================================================================
# 境界積分（Gauss-Legendre 求積）
# =============================================================================
def integrate_edge_admittance_mass(x1, x2, gamma_func, n_gauss=5):
    """
    境界エッジ [x1, x2] 上で γ(x) を含む 2x2 質量行列を計算する。

        M_edge[i, j] = ∫ γ(x) · N_i(x) · N_j(x) dl

    ここで N_1(ξ) = (1-ξ)/2, N_2(ξ) = (1+ξ)/2 は線形シェイプ関数。
    γ(x) は不連続（ステップ関数）でもよい。5 点 Gauss-Legendre 求積は
    エッジ内に最大数個のステップがあっても十分な精度を持つが、より精度が
    必要な場合はステップ位置でエッジを分割するのが望ましい。

    Parameters
    ----------
    x1, x2 : float
        エッジの端点 x 座標 [m]
    gamma_func : callable
        γ(x) を返す関数（スカラー or 1D array を受け取る）
    n_gauss : int, default 5
        Gauss-Legendre 求積点数

    Returns
    -------
    M_edge : (2, 2) complex ndarray
        γ(x) を含む局所質量行列
    """
    if n_gauss == 5:
        xi, w = _GL5_XI, _GL5_W
    else:
        xi, w = np.polynomial.legendre.leggauss(n_gauss)

    L = abs(x2 - x1)
    x_mid = 0.5 * (x1 + x2)
    x_half = 0.5 * (x2 - x1)

    # 求積点
    x_gp = x_mid + x_half * xi
    g_gp = gamma_func(x_gp)
    N1 = 0.5 * (1.0 - xi)
    N2 = 0.5 * (1.0 + xi)

    # ヤコビアン = L/2
    factor = w * g_gp * (L / 2.0)

    M11 = float(np.sum(factor.real * N1 * N1)) + 1j * float(np.sum(factor.imag * N1 * N1))
    M12 = float(np.sum(factor.real * N1 * N2)) + 1j * float(np.sum(factor.imag * N1 * N2))
    M22 = float(np.sum(factor.real * N2 * N2)) + 1j * float(np.sum(factor.imag * N2 * N2))

    M_edge = np.array([[M11, M12], [M12, M22]], dtype=complex)
    return M_edge


def integrate_element_admittance_diag(x1, x2, gamma_func, n_gauss=5):
    """
    BEM 要素 [x1, x2] 上で γ(x) の重み付き平均を計算する。

        γ̄ = (1/L) · ∫ γ(x) dl

    BEM の collocation 法では要素内で γ をスカラー化する場合に使用。
    （より厳密にやるならエッジごとに局所積分を変えるが、本論文の M_FREQ ≈ 35
    程度の解像度では平均値で十分な精度が得られる。）

    Parameters
    ----------
    x1, x2 : float
    gamma_func : callable
    n_gauss : int

    Returns
    -------
    gamma_avg : complex
    """
    if n_gauss == 5:
        xi, w = _GL5_XI, _GL5_W
    else:
        xi, w = np.polynomial.legendre.leggauss(n_gauss)

    x_mid = 0.5 * (x1 + x2)
    x_half = 0.5 * (x2 - x1)
    x_gp = x_mid + x_half * xi
    g_gp = gamma_func(x_gp)

    # ∫γ dl / L = (1/2) Σ w · γ(x_gp)
    return 0.5 * np.sum(w * g_gp)


# =============================================================================
# 動作確認（このファイルを直接実行した場合）
# =============================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("[test] local_impedance.py")

    # Case 1
    x = np.linspace(-2, 2, 200)
    g1 = gamma_case("case1", x, T_slit=0.2, a_slit=0.5)
    print(f"  case1: γ range = [{g1.real.min()}, {g1.real.max()}]")

    # Case 2
    g2 = gamma_case("case2", x, T_slit=0.2, a_slit=0.5,
                     gamma_open=1.0)
    print(f"  case2: γ unique values = {np.unique(g2.real)}")

    # 境界エッジ積分
    M = integrate_edge_admittance_mass(0.0, 0.1,
                                        lambda x: gamma_case("case2", x, 0.2, 0.5))
    print(f"  edge [0, 0.1] admittance mass matrix:")
    print(f"    {M}")

    # 描画
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x, g1.real, "b-", label=r"Case 1: $\gamma(x) = 0$")
    ax.plot(x, g2.real, "r-", label=r"Case 2: $\gamma(x) \in \{0, 1\}$")
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel(r"$\gamma(x)$ (normalized)")
    ax.set_title("Local impedance profile (v3 baseline)")
    ax.legend()
    ax.grid(True, linestyle=":")
    plt.tight_layout()
    plt.show()

    print("[test] OK")
