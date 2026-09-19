"""
create_mesh_fine.py
===================
rectangle2_pml3_reordered.msh より細かいメッシュを生成する。

【実行手順】
  Step 1: このスクリプトを F5 で実行 → .geo ファイルを生成
  Step 2: ターミナルで以下を実行してメッシュ化:
            gmsh rectangle2_pml3_fine.geo -2 -format msh2 -o rectangle2_pml3_fine.msh
  Step 3: 再度このスクリプトを F5 で実行 → ノード並び替え済み .msh を生成

  または REORDER_ONLY = False のまま F5 で実行すると
  gmsh コマンドの自動呼び出しも試みます（gmsh が PATH にある場合）。

【ドメイン構成（元メッシュと同一）】
  全体: x ∈ [-3, 3], y ∈ [-1.5, 3]
  PML 厚さ: 1.0 m（x 両側・y 上側）
  内部領域: x ∈ [-2, 2], y ∈ [-1.5, 2]
  反射面境界: y = -1.5（下面）

【要素サイズ設定】
  元メッシュ:    h ≈ 0.010 m → 約 23 要素/波長 @ 1500 Hz
  ★ 細かいメッシュ: H_FINE で指定（デフォルト 0.005 m → 約 46 要素/波長）

【節点数・計算時間の目安】
  h = 0.010 m → 節点数  313,083、K/M 組み立て約  78 s（現行）
  h = 0.007 m → 節点数  ~630,000、K/M 組み立て約 160 s
  h = 0.005 m → 節点数 ~1,250,000、K/M 組み立て約 320 s
  h = 0.003 m → 節点数 ~3,500,000、K/M 組み立て約 900 s（注意）
"""

import os
import subprocess
import pathlib

# =============================================================================
# ★ ユーザー設定
# =============================================================================

# 目標要素サイズ [m]
# 0.005 → 約 46 要素/波長（推奨バランス）
# 0.007 → 約 33 要素/波長（現行の1.4倍の精度で2倍の計算時間）
H_FINE = 0.005

# 出力ファイル名（_reordered.msh が最終出力）
GEO_FILE        = "rectangle2_pml3_fine.geo"
MSH_RAW_FILE    = "rectangle2_pml3_fine.msh"
MSH_REORDERED   = "rectangle2_pml3_fine_reordered.msh"

# True: .geo ファイルのみ生成（gmsh は手動実行）
# False: gmsh コマンドを自動呼び出し（gmsh が PATH にある場合）
GEO_ONLY = False

# 境界ノード並び替えの対象 y 座標
TARGET_Y  = -1.5
TOLERANCE = 1e-6

# =============================================================================
# ドメインパラメータ（元メッシュと同一）
# =============================================================================
X_FULL_MIN = -3.0
X_FULL_MAX =  3.0
Y_FULL_MIN = -1.5
Y_FULL_MAX =  3.0

PML_THICKNESS = 1.0

# 内部領域の境界
X_INT_MIN = X_FULL_MIN + PML_THICKNESS   # -2.0
X_INT_MAX = X_FULL_MAX - PML_THICKNESS   #  2.0
Y_INT_MAX = Y_FULL_MAX - PML_THICKNESS   #  2.0

# 波長情報（参考表示用）
C    = 343.5
FREQ = 1500.0
LAM  = C / FREQ


# =============================================================================
# Step 1: .geo ファイル生成
# =============================================================================

def write_geo(geo_path: str, h: float) -> None:
    """
    Gmsh .geo ファイルを生成する。

    ドメイン: x ∈ [-3, 3], y ∈ [-1.5, 3]
    境界物理グループ:
      "bottom"   : y = -1.5（反射面）
      "domain"   : 三角形領域全体
    """
    # PML 境界では要素サイズを内部と同じにする（均一メッシュ）
    # 必要なら PML 内だけ粗くすることも可能

    content = f"""// ============================================================
// rectangle2_pml3_fine.geo
// 細かいメッシュ（h = {h:.4f} m）
// ドメイン: x ∈ [{X_FULL_MIN}, {X_FULL_MAX}], y ∈ [{Y_FULL_MIN}, {Y_FULL_MAX}]
// 内部領域: x ∈ [{X_INT_MIN}, {X_INT_MAX}], y ∈ [{Y_FULL_MIN}, {Y_INT_MAX}]
// PML 厚さ: {PML_THICKNESS} m
// 要素サイズ: h = {h:.4f} m
// ============================================================

// 要素サイズ
h = {h:.6f};

// 四隅の点（左下から反時計回り）
Point(1) = {{ {X_FULL_MIN},  {Y_FULL_MIN}, 0, h }};
Point(2) = {{ {X_FULL_MAX},  {Y_FULL_MIN}, 0, h }};
Point(3) = {{ {X_FULL_MAX},  {Y_FULL_MAX}, 0, h }};
Point(4) = {{ {X_FULL_MIN},  {Y_FULL_MAX}, 0, h }};

// 辺
Line(1) = {{1, 2}};  // 下面 y = {Y_FULL_MIN}（反射面）
Line(2) = {{2, 3}};  // 右面
Line(3) = {{3, 4}};  // 上面
Line(4) = {{4, 1}};  // 左面

// 閉ループ → 面
Line Loop(1) = {{1, 2, 3, 4}};
Plane Surface(1) = {{1}};

// 物理グループ
Physical Line("bottom") = {{1}};    // 反射面境界
Physical Line("right")  = {{2}};    // 右面（PML）
Physical Line("top")    = {{3}};    // 上面（PML）
Physical Line("left")   = {{4}};    // 左面（PML）
Physical Surface("domain") = {{1}}; // 全域

// メッシュアルゴリズム（Frontal-Delaunay: 高品質三角形）
Mesh.Algorithm = 6;
Mesh.RecombineAll = 0;
Mesh.CharacteristicLengthMin = {h * 0.5:.6f};
Mesh.CharacteristicLengthMax = {h:.6f};
"""
    with open(geo_path, "w") as f:
        f.write(content)
    print(f"[Step 1] .geo ファイル生成 → {geo_path}")
    print(f"         要素サイズ h = {h:.4f} m")
    print(f"         λ/h = {LAM/h:.1f} 要素/波長 @ {FREQ:.0f} Hz")


# =============================================================================
# Step 2: gmsh でメッシュ化
# =============================================================================

def run_gmsh(geo_path: str, msh_path: str) -> bool:
    """gmsh コマンドを呼び出してメッシュ生成する。"""
    cmd = ["gmsh", geo_path, "-2", "-format", "msh2", "-o", msh_path]
    print(f"\n[Step 2] gmsh 実行: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            print(f"         メッシュ生成完了 → {msh_path}")
            return True
        else:
            print(f"[ERROR] gmsh failed:\n{result.stderr}")
            return False
    except FileNotFoundError:
        print("[ERROR] gmsh が見つかりません。")
        print("        手動で以下を実行してください:")
        print(f"        gmsh {geo_path} -2 -format msh2 -o {msh_path}")
        return False
    except subprocess.TimeoutExpired:
        print("[ERROR] gmsh がタイムアウトしました。")
        return False


# =============================================================================
# Step 3: y = -1.5 境界ノードを先頭に並び替え（remesh2.py と同じロジック）
# =============================================================================

def reorder_msh(input_file: str, output_file: str,
                target_y: float = TARGET_Y, tol: float = TOLERANCE) -> None:
    """
    y = target_y の境界ノードを x 昇順で先頭に並び替えた .msh を生成する。
    remesh2.py と同一のロジック。fem_solver_v2.py の C_offset 算出が正しく動く。
    """
    print(f"\n[Step 3] ノード並び替え: {input_file} → {output_file}")

    with open(input_file, "r") as f:
        lines = f.readlines()

    # --- セクション分割 ---
    header_lines, physical_names_lines, other_sections = [], [], []
    nodes_lines, elements_lines = [], []

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line == "$MeshFormat":
            header_lines = lines[i:i+3]
            i += 3
        elif line == "$PhysicalNames":
            physical_names_lines.append(lines[i]); i += 1
            num = int(lines[i].strip())
            physical_names_lines.append(lines[i]); i += 1
            for _ in range(num):
                physical_names_lines.append(lines[i]); i += 1
            physical_names_lines.append(lines[i]); i += 1  # $EndPhysicalNames
        elif line == "$Nodes":
            nodes_lines.append(lines[i]); i += 1
            num_nodes = int(lines[i].strip())
            nodes_lines.append(lines[i]); i += 1
            for _ in range(num_nodes):
                nodes_lines.append(lines[i]); i += 1
            nodes_lines.append(lines[i]); i += 1  # $EndNodes
        elif line == "$Elements":
            elements_lines.append(lines[i]); i += 1
            num_elements = int(lines[i].strip())
            elements_lines.append(lines[i]); i += 1
            for _ in range(num_elements):
                elements_lines.append(lines[i]); i += 1
            elements_lines.append(lines[i]); i += 1  # $EndElements
        else:
            other_sections.append(lines[i]); i += 1

    # --- ノード情報を辞書に読み込み ---
    nodes = {}
    node_order = []
    for line in nodes_lines[2:-1]:
        parts = line.strip().split()
        nid = int(parts[0])
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        nodes[nid] = (x, y, z)
        node_order.append(nid)

    # y = target_y のノードを抽出して x 昇順でソート
    target_nodes = [(nid, nodes[nid])
                    for nid in node_order
                    if abs(nodes[nid][1] - target_y) < tol]
    target_nodes.sort(key=lambda v: v[1][0])
    other_nodes  = [(nid, nodes[nid])
                    for nid in node_order
                    if abs(nodes[nid][1] - target_y) >= tol]

    print(f"         境界ノード数 (y={target_y}): {len(target_nodes)}")
    print(f"         その他ノード数: {len(other_nodes)}")
    print(f"         合計ノード数: {len(target_nodes) + len(other_nodes)}")

    # 新しい ID マップを作成
    new_id_map = {}
    new_nodes  = []
    new_id = 1

    for nid, coord in target_nodes:
        new_id_map[nid] = new_id
        new_nodes.append((new_id, coord))
        new_id += 1
    for nid, coord in other_nodes:
        new_id_map[nid] = new_id
        new_nodes.append((new_id, coord))
        new_id += 1

    # 要素情報の書き換え
    elements = []
    for line in elements_lines[2:-1]:
        parts = line.strip().split()
        elm_id    = int(parts[0])
        elm_type  = int(parts[1])
        num_tags  = int(parts[2])
        tags      = parts[3:3+num_tags]
        node_ids  = list(map(int, parts[3+num_tags:]))
        new_node_ids = [new_id_map[n] for n in node_ids]
        elements.append((elm_id, elm_type, num_tags, tags, new_node_ids))

    # ファイル書き出し
    with open(output_file, "w") as f:
        for l in header_lines:
            f.write(l)
        for l in physical_names_lines:
            f.write(l)
        for l in other_sections:
            f.write(l)

        f.write("$Nodes\n")
        f.write(f"{len(new_nodes)}\n")
        for nid, (x, y, z) in new_nodes:
            f.write(f"{nid} {x} {y} {z}\n")
        f.write("$EndNodes\n")

        f.write("$Elements\n")
        f.write(f"{len(elements)}\n")
        for elm_id, elm_type, num_tags, tags, node_ids in elements:
            tags_str = " ".join(tags)
            node_str = " ".join(str(n) for n in node_ids)
            f.write(f"{elm_id} {elm_type} {num_tags} {tags_str} {node_str}\n")
        f.write("$EndElements\n")

    print(f"         並び替え済みメッシュ → {output_file}")


# =============================================================================
# 生成結果の確認
# =============================================================================

def check_mesh(msh_path: str) -> None:
    """生成したメッシュの基本統計を表示する。"""
    import numpy as np

    nodes = {}
    triangles = []

    with open(msh_path) as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        if lines[i].strip() == "$Nodes":
            n = int(lines[i+1].strip())
            for j in range(n):
                parts = lines[i+2+j].strip().split()
                nid = int(parts[0])
                nodes[nid] = (float(parts[1]), float(parts[2]))
            i += n + 2
        elif lines[i].strip() == "$Elements":
            n = int(lines[i+1].strip())
            for j in range(n):
                parts = lines[i+2+j].strip().split()
                if int(parts[1]) == 2:  # 三角形要素
                    num_tags = int(parts[2])
                    node_ids = [int(x) for x in parts[3+num_tags:]]
                    triangles.append(node_ids)
            i += n + 2
        else:
            i += 1

    # 要素辺長の統計
    edge_lengths = []
    for tri in triangles[:100000]:
        pts = [nodes[n] for n in tri]
        for a, b in [(0,1),(1,2),(2,0)]:
            dx = pts[a][0]-pts[b][0]
            dy = pts[a][1]-pts[b][1]
            edge_lengths.append(np.sqrt(dx**2+dy**2))

    xs = [v[0] for v in nodes.values()]
    ys = [v[1] for v in nodes.values()]

    print(f"\n[確認] {msh_path}")
    print(f"  節点数    : {len(nodes):,}")
    print(f"  三角形要素数: {len(triangles):,}")
    print(f"  ドメイン   : x=[{min(xs):.2f}, {max(xs):.2f}]  y=[{min(ys):.2f}, {max(ys):.2f}]")
    print(f"  辺長 平均  : {np.mean(edge_lengths):.5f} m")
    print(f"  辺長 最大  : {np.max(edge_lengths):.5f} m")
    print(f"  要素/波長  : {LAM/np.mean(edge_lengths):.1f} (平均) / {LAM/np.max(edge_lengths):.1f} (最小)")

    # 境界ノード数
    bnd_nodes = [nid for nid, (x, y) in nodes.items()
                 if abs(y - TARGET_Y) < TOLERANCE]
    print(f"  境界ノード数 (y={TARGET_Y}): {len(bnd_nodes)}")


# =============================================================================
# メイン
# =============================================================================

if __name__ == "__main__":

    print("=" * 60)
    print(f"  細かいメッシュ生成")
    print(f"  目標要素サイズ: h = {H_FINE:.4f} m")
    print(f"  → λ/h ≈ {LAM/H_FINE:.1f} 要素/波長 @ {FREQ:.0f} Hz")
    print(f"  (元メッシュ: h ≈ 0.010 m → λ/h ≈ {LAM/0.010:.1f})")
    print("=" * 60)

    # Step 1: .geo ファイル生成
    write_geo(GEO_FILE, H_FINE)

    # Step 2: gmsh でメッシュ化
    msh_ok = False
    if not GEO_ONLY:
        msh_ok = run_gmsh(GEO_FILE, MSH_RAW_FILE)
    else:
        print(f"\n[Step 2] GEO_ONLY = True のためスキップ")
        print(f"         手動で以下を実行してください:")
        print(f"         gmsh {GEO_FILE} -2 -format msh2 -o {MSH_RAW_FILE}")

    # Step 3: ノード並び替え
    if msh_ok or pathlib.Path(MSH_RAW_FILE).exists():
        reorder_msh(MSH_RAW_FILE, MSH_REORDERED)

        # 生成結果の確認
        if pathlib.Path(MSH_REORDERED).exists():
            check_mesh(MSH_REORDERED)
            print(f"\n[完了]  {MSH_REORDERED}")
            print(f"\n  次のステップ:")
            print(f"  sim_config.py の MESH_PATH を以下に変更してください:")
            print(f"    MESH_PATH = \"{MSH_REORDERED}\"")
    else:
        if not GEO_ONLY:
            print(f"\n  .geo ファイルのみ生成しました: {GEO_FILE}")
            print(f"  gmsh を手動実行後、このスクリプトを再実行してください。")
