# -*- coding: utf-8 -*-
"""
make_fig4_fig5_surface.py
=========================
図 4（Case 1、平らな剛な面）と図 5（Case 2、周期スリット）に、対象の面の形を描き足す（2026-12-08）。
図 8・図 9 と同じ考え方で、各パネルの下端に実際の面を描く（モデルの形ではない）。
  図 4: 剛な面 → 実線
  図 5: スリットの面 → 剛な部分を線分、開口部をすき間（周期 0.20 m、x mod T が [0.1, 0.2) の部分が剛。実寸）

描画は公開コードの make_fig_composite_5x2_rev5.py をそのまま使う。変えるのは次の 2 行だけ（ソースを読み込んで置き換える）:
  (1) 面の位置の破線（ax.axhline）→ 面の形の描画（draw_surface）
  (2) パネルの縦横比の計算: 表示範囲の下端を y = -1.75 m まで広げた分を反映
音場のデータは変えない。図 4 は公開データのまま、図 5 は参照解だけ無限の面の解（ref_case2_infinite_B.npy。sec4E_table2_reflector_length/bem_reflector_length の「参照 B」＝減衰する成分も含めた
モード整合法の解）に差し替える。これは今の原稿の図 5 と同じ扱い（誤差 6.8 / 6.8 / 8.8 / 8.4%）。

実行 / run:  python make_fig4_fig5_surface.py <公開コードのフォルダ>
出力 / outputs: Fig4.eps / .pdf / .png、Fig5.eps / .pdf / .png（このフォルダ）
"""
import os, sys, shutil, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "..", "nonlocal-reflection-operator-bc")
sys.path.insert(0, REPO)

# ---- 入力をまとめる（公開データの音場 + Case 2 の無限の参照解）----
work = os.path.join(HERE, "_work"); os.makedirs(work, exist_ok=True)
for f in os.listdir(os.path.join(REPO, "data", "fields")):
    shutil.copy(os.path.join(REPO, "data", "fields", f), work)
shutil.copy(os.path.join(REPO, "data", "ref_case1.npy"), work)
shutil.copy(os.path.join(HERE, "ref_case2_infinite_B.npy"), os.path.join(work, "ref_case2.npy"))

import sim_config as cfg
cfg.OUTPUT_DIR = work
src = open(os.path.join(REPO, "make_fig_composite_5x2_rev5.py"), encoding="utf-8").read()
for old, new in [
    ('        ax.axhline(y_bc, color="0.55", lw=0.6, ls="--")\n', '        draw_surface(ax, case, y_bc, ext)\n'),
    ('    r  = (ext[3] - ext[2]) / (ext[1] - ext[0])\n', '    r  = (ext[3] - Y_LOW) / (ext[1] - ext[0])\n'),
]:
    assert src.count(old) == 1, old
    src = src.replace(old, new)

Y_LOW, T_PER = -1.75, 0.20      # 図 8・図 9 と同じ（make_fig8_fig9_bem_fem.py）


def draw_surface(ax, case, y_bc, ext):
    """パネルの下端に対象の面を描く。case1: 剛な面（実線）、case2: スリット（剛な部分だけ線分）"""
    y = y_bc - 0.04
    if case == "case1":
        ax.plot([ext[0], ext[1]], [y, y], color="k", lw=1.3, solid_capstyle="butt")
    else:
        for n in range(int(np.floor(ext[0] / T_PER)) - 1, int(np.ceil(ext[1] / T_PER)) + 1):
            ax.plot([n * T_PER + 0.10, n * T_PER + 0.20], [y, y], color="k", lw=1.3, solid_capstyle="butt")
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(Y_LOW, ext[3])


mod = types.ModuleType("fig_composite_surface")
mod.__dict__.update({"draw_surface": draw_surface, "Y_LOW": Y_LOW, "__name__": "fig_composite_surface", "__file__": os.path.join(REPO, "make_fig_composite_5x2_rev5.py")})
exec(compile(src, "make_fig_composite_5x2_rev5.py (surface strips)", "exec"), mod.__dict__)
mod.SAVE_FMT = ("eps", "pdf", "png")
# 期待値（無限の参照解に対する誤差。原稿の図 4・図 5 のキャプションの値）
mod.EXPECTED["case2"] = {"bem_prop": 6.77, "bem_loc": 6.82, "fem_prop": 8.81, "fem_loc": 8.36}
mod.main()
for case, name in [("case1", "Fig4"), ("case2", "Fig5")]:
    for fmt in ("eps", "pdf", "png"):
        shutil.copy(os.path.join(work, "g5_%s_grid.%s" % (case, fmt)), os.path.join(HERE, "%s.%s" % (name, fmt)))
shutil.rmtree(work)
