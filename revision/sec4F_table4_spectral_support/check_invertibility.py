# -*- coding: utf-8 -*-
"""
check_invertibility.py
======================
スペクトルの台をエバネッセント成分まで広げたときの、(I + C_r) の可逆性の数値的な確認。
I + C_r の最小特異値・最大特異値・条件数を、台 k_max/k = 1, 1.2, 1.5, 2, 3 について求める。
改訂稿 Sec. IV F の「条件数は最大 4.4（Case 2）、25（Case 3 の剛な溝）」の根拠。

  Case 2（周期スリット）: 1500 Hz、bin 間隔 2k/799（表 II の 16 m の設定、M = 800 相当）、モード整合法の次数 8
                          作用素は case2_ext.build_B（半刻みずらした格子）
  Case 3（剛な周期溝）  : 1500 Hz、bin 間隔 2k/400（evanescent_extension_test.py と同じ）、k_max = k は 0.999k で打ち切り
                          作用素は evanescent_extension_test.build_ext

注意: これは数値的な確認であり、可逆性の証明ではない（理論的な条件は今後の課題。Sec. V の項目 (iii)）。
      多孔質材料を含む面（Case 3 の (b)(c)）は確認していない。
      格子点がちょうど ±k に乗る bin 間隔（例: 2k/199 で半刻みずらし）では、溝のモード整合法が 0 割りになるので使わない。

出力: invertibility_I_plus_Cr.csv
実行 / run:  python check_invertibility.py        （1 分程度）
"""
import os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import case2_ext as cx                      # noqa: E402
import groove_bem_compare as gc             # noqa: E402
import evanescent_extension_test as ev      # noqa: E402


def main():
    c0, f = 343.5, 1500.0; k = 2 * np.pi * f / c0
    rows = []
    # ---- Case 2（周期スリット）----
    cx.NORD = 8; dk = 2 * k / 799
    for r in [1.0, 1.2, 1.5, 2.0, 3.0]:
        grid, Cr, B = cx.build_B("slit", k, r, dk)
        s = np.linalg.svd(np.eye(len(grid)) + Cr, compute_uv=False)
        rows.append(("Case 2 (slit), L=16 m setting", r, len(grid), s.min(), s.max(), s.max() / s.min()))
    # ---- Case 3（剛な周期溝）----
    dk = 2 * gc.K / 400
    for r in [0.999, 1.2, 1.5, 2.0, 3.0]:
        grid, Cr, B = ev.build_ext(r * gc.K, dk)
        assert np.all(np.isfinite(Cr))
        s = np.linalg.svd(np.eye(len(grid)) + Cr, compute_uv=False)
        rows.append(("Case 3 (rigid grooves), dk=2k/400", r, len(grid), s.min(), s.max(), s.max() / s.min()))
    with open(os.path.join(HERE, "invertibility_I_plus_Cr.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["case", "kmax_over_k", "M", "sigma_min(I+Cr)", "sigma_max(I+Cr)", "condition_number"])
        for o in rows:
            w.writerow([o[0], o[1], o[2], "%.4e" % o[3], "%.4f" % o[4], "%.3e" % o[5]])
            print("%-36s kmax/k=%.3f M=%4d smin=%.3e smax=%.3f cond=%.2e" % o)


if __name__ == "__main__":
    main()
