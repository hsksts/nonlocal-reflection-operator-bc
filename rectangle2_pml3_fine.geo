// ============================================================
// rectangle2_pml3_fine.geo
// 細かいメッシュ（h = 0.0050 m）
// ドメイン: x ∈ [-3.0, 3.0], y ∈ [-1.5, 3.0]
// 内部領域: x ∈ [-2.0, 2.0], y ∈ [-1.5, 2.0]
// PML 厚さ: 1.0 m
// 要素サイズ: h = 0.0050 m
// ============================================================

// 要素サイズ
h = 0.005000;

// 四隅の点（左下から反時計回り）
Point(1) = { -3.0,  -1.5, 0, h };
Point(2) = { 3.0,  -1.5, 0, h };
Point(3) = { 3.0,  3.0, 0, h };
Point(4) = { -3.0,  3.0, 0, h };

// 辺
Line(1) = {1, 2};  // 下面 y = -1.5（反射面）
Line(2) = {2, 3};  // 右面
Line(3) = {3, 4};  // 上面
Line(4) = {4, 1};  // 左面

// 閉ループ → 面
Line Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

// 物理グループ
Physical Line("bottom") = {1};    // 反射面境界
Physical Line("right")  = {2};    // 右面（PML）
Physical Line("top")    = {3};    // 上面（PML）
Physical Line("left")   = {4};    // 左面（PML）
Physical Surface("domain") = {1}; // 全域

// メッシュアルゴリズム（Frontal-Delaunay: 高品質三角形）
Mesh.Algorithm = 6;
Mesh.RecombineAll = 0;
Mesh.CharacteristicLengthMin = 0.002500;
Mesh.CharacteristicLengthMax = 0.005000;
