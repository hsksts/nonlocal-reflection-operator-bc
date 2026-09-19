"""
mode_matching_utils.py
======================
モードマッチング法の共通関数（cr_builder_v2.py / reference_solver_v2.py から import）

【変更履歴】
  v2: cr_builder.py / reference_solver.py で重複定義されていた
      _ky_complex / _mode_matching を本モジュールに統合。
      以降はここを編集すれば両スクリプトに反映される。
"""

import numpy as np


def ky_complex(kx_val: complex, k: float) -> complex:
    """
    法線波数 ky = sqrt(k² - kx²) を返す。
    エバネッセント成分（|kx| > k）は +i*sqrt(kx²-k²) とする
    （反射モード exp(+i ky y)・時間因子 exp(-iωt) の規約で上方に減衰する物理枝。
      論文 Sec. IV A の k_⊥,n = i sqrt(k_Γ,n² - k²) に対応）。

    [2026-09 修正] 旧版は -i*sqrt(kx²-k²)（上方増大枝）を返していた。伝搬成分のみを
    合成する参照解・Cr では場は有界だが、MM 連立系の対角項 i(kγ ± κ) を通じて
    伝搬次数の反射係数にも影響し、独立解（局所アドミタンス BEM/FEM）との比較で
    非物理側であることが確認されたため修正。詳細は docs/branch_fix.md 参照。
    """
    kx_r = np.real(kx_val)
    if k**2 > kx_r**2:
        return np.sqrt(k**2 - kx_val**2 + 0j)
    else:
        return 1j * np.sqrt(kx_r**2 - k**2)


def mode_matching(kx0: float, k: float, T: float, a: float,
                  M: int, N: int,
                  gamma1: complex, gamma2: complex):
    """
    周期アドミタンス境界に対するモードマッチング法。

    境界条件（Robin 型）:
        ∂p/∂y + i k γ(x) p = 0  at y = 0
    ここで γ(x) = γ1（x mod T < a*T）, γ2（それ以外）

    【重要・登録規約の注意】
        本実装のフーリエ係数は exp(+2πi m a) を採用している（標準的な
        exp(-2πi m a) ではない）。このため γ(x) の実効パターンは上の素朴な
        記述に対して左右反転しており、a=0.5 では実際には
            γ2（第2領域）が x mod T ∈ [0, a*T)
            γ1（第1領域）が x mod T ∈ [a*T, T)
        に対応する。MM/Cr/参照解は同じ規約で自己整合しているため本体は不変で
        よいが、別に対角アドミタンス γ(x) を組む局所モデル等は、この反転を
        踏まえて (-x) mod T で登録しないと左右ミラー誤りになる。
        （make_fig_local_comparison.py の local_gamma 参照）

    Parameters
    ----------
    kx0          : 入射平面波の接線波数 [rad/m]
    k            : 音響波数 [rad/m]
    T            : 境界周期 [m]
    a            : 開口率 (0 < a < 1)
    M, N         : 行・列方向の打ち切り次数
    gamma1       : 第1領域のアドミタンス（x mod T < a*T）
    gamma2       : 第2領域のアドミタンス（それ以外）

    Returns
    -------
    R    : 反射係数ベクトル  shape (2N+1,) complex
           n 番目の要素が回折次数 n-N に対応
    kxn  : 反射波の接線波数  shape (2N+1,) complex
    """
    gamma_ave = gamma1 * a + gamma2 * (1.0 - a)
    ky0 = ky_complex(kx0, k)

    # 出力モードの法線波数を事前計算
    kym = np.array([ky_complex(kx0 + 2*np.pi*(i - M) / T, k)
                    for i in range(2*M + 1)], dtype=complex)

    # 係数行列 Cmat (2M+1 × 2N+1)
    Cmat = np.zeros((2*M + 1, 2*N + 1), dtype=complex)
    for i in range(2*M + 1):
        for j in range(2*N + 1):
            m = (i - M) - (j - N)
            if m == 0:
                Cmat[i, j] = 1j * (k * gamma_ave + kym[i])
            else:
                Cmat[i, j] = (-k * (gamma1 - gamma2) / (2*np.pi * m)
                              * (1.0 - np.exp(2j * np.pi * m * a)))

    # 右辺ベクトル R_prime (2M+1,)
    R_prime = np.zeros(2*M + 1, dtype=complex)
    for i in range(2*M + 1):
        alpha = i - M
        if alpha == 0:
            R_prime[i] = -1j * (k * gamma_ave - ky0)
        else:
            R_prime[i] = (k * (gamma1 - gamma2) / (2*np.pi * alpha)
                          * (1.0 - np.exp(2j * np.pi * alpha * a)))

    R   = np.linalg.lstsq(Cmat, R_prime, rcond=None)[0]
    kxn = np.array([kx0 + 2*np.pi*(i - N) / T for i in range(2*N + 1)],
                   dtype=complex)
    return R, kxn
