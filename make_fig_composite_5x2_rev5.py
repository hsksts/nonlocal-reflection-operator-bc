# -*- coding: utf-8 -*-
"""
make_fig_composite_5x2_rev5.py
=========================================================================
rev.4 からの差分は「εの原因切り分け診断」のみ。図のレイアウト/描画は不変。

【背景 (S1: 図中 ε が本文と食い違う)】
  Case2 で図中 ε (BEM proposed=4.1%) が本文/確定値 (2.32%) と食い違う。
  一方 BEM local(16.0%)・FEM proposed(6.0%)・FEM local(16.7%) は確定値と一致。
  → "ずれるのは BEM proposed だけ" という非対称は、大域位相オフセット
     (registration ズレ) で定量的に説明できる:
        ε_obs ≈ sqrt(ε0^2 + φ^2)
        2.3% + φ≈3.4%(≈2°) → 4.1% (BEM prop)
        16.0% は φ が埋もれて不変, FEM は φ≈0 で不変。
  rev.4 の _rel_l2 は Eq.(36) の "生の複素 L2 比" で、位相整合をしていない。
  本文は "registered to the same phase origin" と述べているのに、
  図スクリプトだけ登録していないのが不整合の本体である可能性が高い。

【rev.5 が追加する診断 (εは捏造しない)】
  (1) provenance: 各 .npy の実パス・更新時刻(mtime)・shape・dtype・||·|| を印字
      → stale(古い)ファイルや形状不一致を即検出。
  (2) 全 ref 候補に対する ε を印字
      → "どの ref を読むと 2.3% になるか" を可視化(ref 取り違えの検出)。
  (3) 大域位相整合後の ε と最適位相 φ(deg) を印字 (診断専用)
      → φ が数度で整合後 ε が確定値に一致するなら、原因は registration。
  (4) REGISTER_PHASE フラグ
      False(既定): Eq.(36) の生値をそのまま図に印字 (rev.4 と同一挙動)。
      True        : 各場を ref に大域位相整合してから ε/差分を計算。
                    ※ これは Eq.(36) とは別メトリクス。投稿図では原則使わず、
                      "正しく登録された場ファイルを読む" ことで 2.3% を出すのが筋。
                      (True は「位相が原因」を図の上で確認するための一時手段)

【推奨ワークフロー】
  1) REGISTER_PHASE=False のまま実行 → 下部の診断テーブルを読む。
  2) 判定:
     - 整合後 ε ≈ 2.3% かつ φ が数度      → 原因(A) registration。
       正解は「BEM proposed ソルバを再実行し、ref と同一位相原点で
       登録された bem_case2_M200_pobs.npy を保存」→ 生 ε が 2.3% になる。
     - 別の ref 候補で ε ≈ 2.3%            → 原因(B) ref 取り違え。
       _find_field の ref 候補順を正しい ref に合わせる。
     - mtime が古い / 他ファイルより前     → 原因(C) stale。該当ソルバを再実行。
  3) 原因を潰したら REGISTER_PHASE=False のまま再実行し、
     生 ε が 2.32/6.20/16.04/16.64 に一致することを確認 → EPS を差し替え。
     cp results/g5_case*_grid.eps paper_figs/ ; pdflatex ×2。

【使い方】
  python make_fig_composite_5x2_rev5.py
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

import sim_config as cfg

# =============================================================================
# 設定
# =============================================================================
RESULTS_DIR = cfg.OUTPUT_DIR
M_FREQ      = 200
CASES       = ["case1", "case2"]
SAVE_FMT    = ("eps", "pdf")
LOCAL_KIND  = "normal"    # "normal"(A: γ_open=1.0) / "tuned"(B: γ_open=cosθ)

# --- rev.5 追加フラグ -------------------------------------------------------
DIAGNOSE       = True     # 診断テーブルを出力(原因切り分け)
REGISTER_PHASE = False    # 診断専用: True で ref に大域位相整合してから ε/差分
                          #   ※ 既定 False(= Eq.(36) の生値, rev.4 と同一)。
# ---------------------------------------------------------------------------

# 確定値(照合用)。図の生 ε がこれに一致すべき。
EXPECTED = {
    "case1": {"bem_prop": 2.58, "bem_loc": 2.58, "fem_prop": 5.98, "fem_loc": 5.98},
    "case2": {"bem_prop": 2.30, "bem_loc": 5.26, "fem_prop": 6.08, "fem_loc": 7.10},   # 2026-09 decay枝(ky_complex修正)後の値
}

P_VMAX     = 0.08
D_VMAX     = None
DIFF_SCALE = 1e3
CMAP_FIELD, CMAP_DIFF = "Reds", "Blues"

FIG_W   = 7.0
ML      = 0.44
GAP     = 0.06
CB_GAP  = 0.10
CB_W    = 0.11
CB_TXT  = 0.50
MR      = 0.03
TITLE_H = 0.21
MB      = 0.40
MT      = 0.03

FS = 7
_RC = {
    "savefig.bbox":      "standard",
    "font.family":       "STIXGeneral",
    "mathtext.fontset":  "stix",
    "font.size":         FS,
    "axes.labelsize":    FS,
    "xtick.labelsize":   FS,
    "ytick.labelsize":   FS,
    "axes.titlesize":    FS,
}
plt.rcParams.update(_RC)

HEADS = [("ref",      "(a) Reference (MM)"),
         ("bem_prop", "(b) BEM, proposed"),
         ("bem_loc",  "(c) BEM, local"),
         ("fem_prop", "(d) FEM, proposed"),
         ("fem_loc",  "(e) FEM, local")]
DIFF_TTLS = {"bem_prop": "(f) BEM, proposed",
             "bem_loc":  "(g) BEM, local",
             "fem_prop": "(h) FEM, proposed",
             "fem_loc":  "(i) FEM, local"}


# =============================================================================
# ファイル探索 (複数命名候補を順に試し、無ければ全候補を表示して停止)
# =============================================================================
def _cands(rel_names):
    out = []
    for name in rel_names:
        out.append(os.path.join(RESULTS_DIR, name))
        out.append(name)
    return out


def _ref_names(case):
    return [f"ref_{case}.npy",
            f"bem_{case}_M{M_FREQ:03d}_pref.npy",
            f"fem_{case}_M{M_FREQ:03d}_pref.npy"]


def _field_names(kind, case):
    loc_tag = "loc_tuned" if LOCAL_KIND == "tuned" else "loc"
    table = {
        "ref":      _ref_names(case),
        "bem_prop": [f"bem_{case}_M{M_FREQ:03d}_pobs.npy"],
        "fem_prop": [f"fem_{case}_M{M_FREQ:03d}_pobs.npy"],
        "bem_loc":  [f"bem_{loc_tag}_{case}_pobs.npy"],
        "fem_loc":  [f"fem_{loc_tag}_{case}_pobs.npy"],
    }
    return table[kind]


def _find_field(kind, case):
    cands = _cands(_field_names(kind, case))
    for p in cands:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"[{case}] {kind} の場が見つかりません。探索した候補:\n  "
        + "\n  ".join(cands)
        + "\n  → 対応するソルバを実行してください:\n"
        + "    proposed: bem/fem_solver_v2_single_fixed.py\n"
        + "    local(A): bem/fem_solver_local_v3.py")


def _existing_refs(case):
    """存在する ref 候補を (パス) のリストで返す(診断用)。"""
    found = []
    for p in _cands(_ref_names(case)):
        if os.path.exists(p) and p not in found:
            found.append(p)
    return found


def _file_info(path):
    st = os.stat(path)
    mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))
    return mtime, st.st_size


def _load(kind, case, verbose=True):
    p = _find_field(kind, case)
    a = np.load(p).astype(np.complex128)
    if verbose:
        mtime, size = _file_info(p)
        print(f"    [{case}] {kind:9s} ← {os.path.basename(p):32s} "
              f"shape={a.shape} mtime={mtime} ||.||={np.linalg.norm(a.ravel()):.4g}")
    return a, p


def _load_raw(path):
    return np.load(path).astype(np.complex128)


# =============================================================================
# ε とその位相診断
# =============================================================================
def _optimal_phase(p, ref, mask):
    """min_phi || p e^{i phi} - ref || を与える最適大域位相 phi (rad)。
    phi* = angle( sum(conj(p) * ref) )。"""
    ip = np.vdot(p[mask], ref[mask])      # = sum(conj(p) * ref)
    return float(np.angle(ip))


def _rel_l2(p, ref, register=False):
    """相対 L2 誤差。register=True なら ref に大域位相整合してから評価。
    戻り値 (eps, phi_deg)。register=False のとき phi_deg=0。"""
    p = np.asarray(p).ravel()
    r = np.asarray(ref).ravel()
    mask = ~np.isnan(p) & ~np.isnan(r)
    phi = 0.0
    if register:
        phi = _optimal_phase(p, r, mask)
        p = p * np.exp(1j * phi)
    num = np.linalg.norm((p - r)[mask])
    den = np.linalg.norm(r[mask])
    return float(num / den), float(np.degrees(phi))


# =============================================================================
# 診断テーブル
# =============================================================================
def diagnose(case, P_raw, P_path, ref_loaded, ref_path):
    print("\n  " + "-" * 74)
    print(f"  [診断] {case}: ε の内訳(生 / 位相整合後 / 最適位相φ / 全ref候補)")
    print("  " + "-" * 74)
    exp = EXPECTED[case]
    refs = _existing_refs(case)
    print(f"    使用中 ref: {os.path.basename(ref_path)}  "
          f"(存在する ref 候補: {[os.path.basename(x) for x in refs]})")
    hdr = f"    {'panel':9s} {'raw ε':>8} {'align ε':>8} {'φ(deg)':>7} {'expect':>7}   {'ε vs 各ref候補'}"
    print(hdr)
    for key in ("bem_prop", "bem_loc", "fem_prop", "fem_loc"):
        eps_raw, _   = _rel_l2(P_raw[key], ref_loaded, register=False)
        eps_reg, phi = _rel_l2(P_raw[key], ref_loaded, register=True)
        per_ref = []
        for rp in refs:
            e, _ = _rel_l2(P_raw[key], _load_raw(rp), register=False)
            per_ref.append(f"{os.path.basename(rp)}={e*100:.2f}%")
        flag = "" if abs(eps_raw*100 - exp[key]) < 0.15 else "  <-- 生値が確定値と不一致"
        print(f"    {key:9s} {eps_raw*100:7.2f}% {eps_reg*100:7.2f}% "
              f"{phi:7.2f} {exp[key]:6.2f}%   " + " | ".join(per_ref) + flag)
    print("  " + "-" * 74)
    print("    読み方:")
    print("      ・align ε が expect に一致 & φ が数度  → 原因(A) 位相registration。")
    print("        正解=proposedソルバ再実行でref同一位相の場を保存(生εが一致するように)。")
    print("      ・別 ref 候補で expect に一致          → 原因(B) ref取り違え(候補順を修正)。")
    print("      ・mtime が他より古い                   → 原因(C) stale(該当ソルバ再実行)。")
    print("  " + "-" * 74 + "\n")


# =============================================================================
# 合成図の構築 (rev.4 と同一。ε の出所だけ main 側で切替)
# =============================================================================
def build_composite(case, ref, P, eps, ext, src_pos, y_bc):
    plt.rcParams.update(_RC)
    r  = (ext[3] - ext[2]) / (ext[1] - ext[0])
    pw = (FIG_W - ML - (CB_GAP + CB_W + CB_TXT) - 4*GAP - MR) / 5
    ph = pw * r
    fig_h = MT + TITLE_H + ph + TITLE_H + ph + MB
    print(f"  [{case}] panel {pw:.3f}x{ph:.3f} in, figure {FIG_W}x{fig_h:.2f} in")

    fig = plt.figure(figsize=(FIG_W, fig_h))

    def ax_at(row, col):
        x = ML + col * (pw + GAP)
        y = MB + (ph + TITLE_H) if row == 0 else MB
        return fig.add_axes([x/FIG_W, y/fig_h, pw/FIG_W, ph/fig_h])

    def decorate(ax, show_x, show_y):
        ax.axhline(y_bc, color="0.55", lw=0.6, ls="--")
        ax.plot(src_pos[0], src_pos[1], "k*", ms=4, zorder=5)
        ax.set_xticks([-2, 0, 2]); ax.set_yticks([-1, 0, 1])
        ax.tick_params(length=2, labelsize=FS,
                       labelbottom=show_x, labelleft=show_y)
        if show_x: ax.set_xlabel("$x$ (m)", labelpad=1, fontsize=FS)
        if show_y: ax.set_ylabel("$y$ (m)", labelpad=1, fontsize=FS)

    d_vmax = (D_VMAX if D_VMAX is not None
              else float(np.percentile(np.abs(P["bem_loc"] - ref), 99)))

    for c, (key, ttl) in enumerate(HEADS):
        ax = ax_at(0, c)
        d  = ref if key == "ref" else P[key]
        im1 = ax.imshow(np.abs(d), origin="lower", extent=ext, aspect="equal",
                        cmap=CMAP_FIELD, vmin=0, vmax=P_VMAX,
                        interpolation="bilinear")
        ax.set_title(ttl, pad=3, fontsize=FS)
        decorate(ax, show_x=False, show_y=(c == 0))

    for j, key in enumerate(["bem_prop", "bem_loc", "fem_prop", "fem_loc"]):
        ax = ax_at(1, j + 1)
        im2 = ax.imshow(np.abs(P[key] - ref) * DIFF_SCALE, origin="lower",
                        extent=ext, aspect="equal", cmap=CMAP_DIFF,
                        vmin=0, vmax=d_vmax * DIFF_SCALE,
                        interpolation="bilinear")
        ax.set_title(rf"{DIFF_TTLS[key]}, $\varepsilon={eps[key]*100:.1f}\%$",
                     pad=3, fontsize=FS)
        decorate(ax, show_x=True, show_y=(j == 0))

    fig.text((ML + pw/2)/FIG_W, (MB + ph/2)/fig_h,
             "$|p-p_{\\mathrm{ref}}|$\n(difference)",
             ha="center", va="center", fontsize=FS)

    cbx = ML + 5*pw + 4*GAP + CB_GAP
    for row, (im, lab) in enumerate(
            [(im1, "$|p|$"),
             (im2, r"$|p-p_{\mathrm{ref}}|\ (\times 10^{-3})$")]):
        y = MB + (ph + TITLE_H) if row == 0 else MB
        cax = fig.add_axes([cbx/FIG_W, y/fig_h, CB_W/FIG_W, ph/fig_h])
        cb  = fig.colorbar(im, cax=cax)
        cb.set_label(lab, fontsize=FS)
        cb.locator = ticker.MaxNLocator(nbins=5); cb.update_ticks()
        cb.ax.tick_params(labelsize=FS, length=2)

    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    for row_axes in (fig.axes[:5], fig.axes[5:9]):
        exts = []
        for a in row_axes:
            t = a.title
            if t.get_text():
                bb = t.get_window_extent(ren)
                exts.append((bb.x0/fig.dpi, bb.x1/fig.dpi, t.get_text()))
        exts.sort()
        for (x0a, x1a, ta), (x0b, x1b, tb_) in zip(exts, exts[1:]):
            if x1a > x0b + 0.005:
                print(f"    [警告] サブラベル衝突: '{ta}' × '{tb_}'")

    tb = fig.get_tightbbox(ren)
    ov = [max(0.0, -tb.x0), max(0.0, -tb.y0),
          max(0.0, tb.x1 - FIG_W), max(0.0, tb.y1 - fig_h)]
    if max(ov) > 0.005:
        print(f"    [警告] はみ出し {['%.3f' % v for v in ov]}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    for fmt in SAVE_FMT:
        fig.savefig(os.path.join(RESULTS_DIR, f"g5_{case}_grid.{fmt}"))
    plt.close(fig)


# =============================================================================
# メイン
# =============================================================================
def main():
    ext = [cfg.OBS_X[0], cfg.OBS_X[-1], cfg.OBS_Y[0], cfg.OBS_Y[-1]]
    all_eps = {}
    print(f"[make_fig_composite rev.5]  local種別={LOCAL_KIND}  "
          f"REGISTER_PHASE={REGISTER_PHASE}\n")

    for case in CASES:
        ref, ref_path = _load("ref", case)
        P_raw, P_path = {}, {}
        for k in ("bem_prop", "bem_loc", "fem_prop", "fem_loc"):
            P_raw[k], P_path[k] = _load(k, case)

        # 形状チェック(グリッド不一致の即検出)
        for k, v in P_raw.items():
            if v.shape != ref.shape:
                print(f"    [警告] {case} {k}: shape {v.shape} が ref {ref.shape} と不一致"
                      f" → グリッド不整合の可能性")

        # 診断(原因切り分け)
        if DIAGNOSE:
            diagnose(case, P_raw, P_path, ref, ref_path)

        # 図に載せる ε と場(既定は生値=Eq.(36))
        if REGISTER_PHASE:
            P_use, eps = {}, {}
            for k, v in P_raw.items():
                _, phi_deg = _rel_l2(v, ref, register=True)
                v_reg = v * np.exp(1j * np.radians(phi_deg))
                P_use[k] = v_reg
                eps[k], _ = _rel_l2(v_reg, ref, register=False)
        else:
            P_use = P_raw
            eps = {k: _rel_l2(v, ref, register=False)[0] for k, v in P_raw.items()}

        all_eps[case] = eps
        build_composite(case, ref, P_use, eps, ext, cfg.SOURCE_POS, cfg.Y_BC)

    # ε 一覧(キャプション照合用)
    print("\n" + "=" * 62)
    print(f" ε 一覧 (v5-1 キャプション更新用)  REGISTER_PHASE={REGISTER_PHASE}")
    print("=" * 62)
    print(f"  {'':10s} {'BEM prop':>9} {'BEM loc':>9} "
          f"{'FEM prop':>9} {'FEM loc':>9}")
    for case in CASES:
        e = all_eps[case]
        print(f"  {case:10s} "
              f"{e['bem_prop']*100:>8.2f}% {e['bem_loc']*100:>8.2f}% "
              f"{e['fem_prop']*100:>8.2f}% {e['fem_loc']*100:>8.2f}%")
    print("=" * 62)
    print("  期待 (angle版確定値):")
    for case in CASES:
        x = EXPECTED[case]
        print(f"  {case:10s} {x['bem_prop']:>8.2f}% {x['bem_loc']:>8.2f}% "
              f"{x['fem_prop']:>8.2f}% {x['fem_loc']:>8.2f}%")
    print("=" * 62)
    print("  → 生 ε が期待値に一致したら EPS を paper_figs/ に反映。不一致なら上の診断を参照。")


if __name__ == "__main__":
    main()
