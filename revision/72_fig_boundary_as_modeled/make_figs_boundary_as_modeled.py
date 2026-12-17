# -*- coding: utf-8 -*-
"""
make_figs_boundary_as_modeled.py（2026-12-17）
=============================================
図 4・5・8・9 の各パネルの下端に描く面を、「実際の面」から「そのモデルで実際に使っている境界（メッシュ）」に変える。
  - 提案法（作用素 B_Gamma をのせた平らな境界）: 灰色の実線（形状を持たない平らなメッシュ）
  - 面の部分ごとにアドミタンスを与える平らな境界（局所作用モデル、モード整合法の参照解、剛な面）:
        剛な部分を黒い線分、開口部（スリットの開口、溝の開口）をすき間で描く。剛な面は切れ目のない黒い実線
  - 溝をメッシュで表したモデル（図 9 の参照解）: 櫛の歯の形（深さは誇張）
音場のデータと誤差の値は変えない。描画は既存のスクリプトのソースを読み込み、面を描く呼び出しだけを置き換える。
  図 4・5: 47_fig4_fig5_surface/make_fig4_fig5_surface.py と同じ手順（公開コードの make_fig_composite_5x2_rev5.py を使う）
  図 8・9: 44_fig_bem_fem_rows/make_fig8_fig9_bem_fem.py の draw、draw_fig9 を使う（保存済みの音場を読むだけ。計算はしない）。
           図 8 の境界要素法の音場は、打ち切り次数 8 のもの（53_order_unification/fig8new_fields_order8.npz）
実行: python make_figs_boundary_as_modeled.py [公開コードのフォルダ] [--skip45] [--skip89]
      （公開リポジトリの revision/ の下にある場合、フォルダの指定は不要）
出力: このフォルダに Fig4 / Fig5 / Fig8 / Fig9 の .eps / .pdf / .png
"""
import os, sys, shutil, types, tempfile
import numpy as np
import matplotlib; matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.join(HERE, "..")
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
if _args:
    REPO = _args[0]
elif os.path.exists(os.path.join(REV, "..", "make_fig_composite_5x2_rev5.py")):
    REPO = os.path.join(REV, "..")                                   # 公開リポジトリの revision/ の下に置かれている場合
else:
    REPO = os.path.join(REV, "..", "nonlocal-reflection-operator-bc")   # 検討フォルダの隣にある場合
T_PER, Y_LOW = 0.20, -1.75
GRAY = "0.45"     # 作用素をのせた平らな境界の色


def strip(a, kind, x0, x1, y_surf, rigid_from):
    """面を描く。kind: "flat"（作用素の平らな境界、灰色の実線）、"rigid"（剛な面、黒い実線）、
    "pattern"（剛な部分だけ黒い線分。rigid_from は各周期で剛な部分が始まる位置 [m]、長さは 0.10 m）、
    "groove"（溝をメッシュで表した境界。櫛の歯の形、深さは誇張）"""
    y = y_surf - 0.04
    n0 = int(np.floor(x0 / T_PER)) - 1; n1 = int(np.ceil(x1 / T_PER)) + 1
    if kind == "flat":
        a.plot([x0, x1], [y, y], color=GRAY, lw=1.3, solid_capstyle="butt")
    elif kind == "rigid":
        a.plot([x0, x1], [y, y], color="k", lw=1.3, solid_capstyle="butt")
    elif kind == "pattern":
        for n in range(n0, n1):
            a.plot([n * T_PER + rigid_from, n * T_PER + rigid_from + 0.10], [y, y], color="k", lw=1.3, solid_capstyle="butt", clip_on=True)
    elif kind == "groove":
        a.fill_between([x0, x1], Y_LOW, y_surf, color="0.25", lw=0)
        for n in range(n0, n1):
            xa = n * T_PER + 0.05
            a.fill_between([xa, xa + 0.10], y_surf - 0.16, y_surf, color="w", lw=0)
    a.set_xlim(x0, x1)


# ============================================================ 図 4・図 5
def make_fig4_fig5():
    sys.path.insert(0, REPO)
    work = tempfile.mkdtemp(prefix="fig45_")          # 作業用（接続フォルダの外。接続フォルダでは削除できないため）
    for f in os.listdir(os.path.join(REPO, "data", "fields")):
        shutil.copy(os.path.join(REPO, "data", "fields", f), work)
    shutil.copy(os.path.join(REPO, "data", "ref_case1.npy"), work)
    shutil.copy(os.path.join(REV, "47_fig4_fig5_surface", "ref_case2_infinite_B.npy"), os.path.join(work, "ref_case2.npy"))
    import sim_config as cfg
    cfg.OUTPUT_DIR = work
    src = open(os.path.join(REPO, "make_fig_composite_5x2_rev5.py"), encoding="utf-8").read()
    for old, new in [
        ('        ax.axhline(y_bc, color="0.55", lw=0.6, ls="--")\n',
         '        draw_surface(ax, case, y_bc, ext, int(round((ax.get_position().x0 * FIG_W - ML) / (pw + GAP))))\n'),
        ('    r  = (ext[3] - ext[2]) / (ext[1] - ext[0])\n', '    r  = (ext[3] - Y_LOW) / (ext[1] - ext[0])\n'),
    ]:
        assert src.count(old) == 1, old
        src = src.replace(old, new)

    def draw_surface(ax, case, y_bc, ext, col):
        # 列: 0 参照解、1 境界要素法・提案法、2 境界要素法・局所作用、3 有限要素法・提案法、4 有限要素法・局所作用
        if col in (1, 3):
            kind = "flat"
        else:
            kind = "rigid" if case == "case1" else "pattern"
        strip(ax, kind, ext[0], ext[1], y_bc, 0.10)          # スリット: x mod T が [0.1, 0.2) の部分が剛
        ax.set_ylim(Y_LOW, ext[3])

    mod = types.ModuleType("fig_composite_as_modeled")
    mod.__dict__.update({"draw_surface": draw_surface, "Y_LOW": Y_LOW, "__name__": "fig_composite_as_modeled",
                         "__file__": os.path.join(REPO, "make_fig_composite_5x2_rev5.py")})
    exec(compile(src, "make_fig_composite_5x2_rev5.py (boundary as modeled)", "exec"), mod.__dict__)
    mod.SAVE_FMT = ("eps", "pdf", "png")
    mod.EXPECTED["case2"] = {"bem_prop": 6.80, "bem_loc": 6.82, "fem_prop": 8.81, "fem_loc": 8.36}
    mod.main()
    for case, name in [("case1", "Fig4"), ("case2", "Fig5")]:
        for fmt in ("eps", "pdf", "png"):
            shutil.copy(os.path.join(work, "g5_%s_grid.%s" % (case, fmt)), os.path.join(HERE, "%s.%s" % (name, fmt)))
    shutil.rmtree(work, ignore_errors=True)


# ============================================================ 図 8・図 9
def make_fig8_fig9():
    path = os.path.join(REV, "44_fig_bem_fem_rows", "make_fig8_fig9_bem_fem.py")
    src = open(path, encoding="utf-8").read()
    reps = [
        ('            draw_surface(a, surface)\n', '            draw_surface(a, KINDS8[c])\n', 1),
        ('        draw_surface(a, "groove")\n', '        draw_surface(a, KINDS9[c])\n', 1),
        ('            draw_surface(b, "groove")\n', '            draw_surface(b, KINDS9[c])\n', 1),
        ('fig.savefig(os.path.join(HERE, fname + "." + ext), dpi=400)', 'fig.savefig(os.path.join(OUT, fname + "." + ext), dpi=400)', 2),
        # 図 8 の境界要素法の音場と誤差は、モード整合法の打ち切り次数 8 で計算し直したもの（53_order_unification）を使う
        ('os.path.join(REV, "42_fig_case2_L16", "fig8new_fields.npz")', 'os.path.join(REV, "53_order_unification", "fig8new_fields_order8.npz")', 1),
        ('os.path.join(REV, "42_fig_case2_L16", "fig8new_values.csv")', 'os.path.join(REV, "53_order_unification", "fig8new_values_order8.csv")', 1),
    ]
    for old, new, cnt in reps:
        assert src.count(old) == cnt, (old, src.count(old))
        src = src.replace(old, new)
    mod = types.ModuleType("fig8_fig9_as_modeled")
    mod.__dict__.update({"__name__": "fig8_fig9_as_modeled", "__file__": path, "OUT": HERE,
                         # 図 8（スリット、L = 16 m）: 列は 局所作用、作用素（伝搬成分）、作用素（3k）
                         "KINDS8": ["slit", "flat", "flat"],
                         # 図 9（溝）: 参照解（溝をメッシュで表す）、[局所作用、作用素、作用素] x 2
                         "KINDS9": ["groove", "gpat", "flat", "flat", "gpat", "flat", "flat"]})
    exec(compile(src, path, "exec"), mod.__dict__)

    def draw_surface(a, kind):
        ext = mod.EXT
        a.set_ylim(Y_LOW, ext[3])
        if kind == "slit":
            strip(a, "pattern", ext[0], ext[1], mod.Y_SURF, 0.10)      # スリット: 剛な部分は x mod T が [0.1, 0.2)
        elif kind == "gpat":
            strip(a, "pattern", ext[0], ext[1], mod.Y_SURF, 0.15)      # 溝の開口は [0.05, 0.15)。剛な部分は [0.15, 0.25)
        else:
            strip(a, kind, ext[0], ext[1], mod.Y_SURF, 0.0)
    mod.draw_surface = draw_surface
    it8, case1_fem = mod.load_fig8(); it9 = mod.load_fig9()
    v8 = float(np.percentile(it8[0][0], 99)); v9 = float(np.percentile(it9[0][0], 99))
    mod.draw(it8, ["Local", "Propagating only", "$k_{\\max}=3k$"], v8, "Fig8", "slit")
    mod.draw_fig9(mod.load_fig9_abs(), it9, 0.08, v9, "Fig9")
    print("Fig8 errors:", ["%.2f" % e for f, e in it8]); print("Fig9 errors:", ["%.2f" % e for f, e in it9])


if __name__ == "__main__":
    which = [a for a in sys.argv[1:] if a.startswith("--")]          # --skip45: 図 4・5 を描かない、--skip89: 図 8・9 を描かない
    if "--skip45" not in which:
        make_fig4_fig5()
    if "--skip89" not in which:
        make_fig8_fig9()
    print("done")
