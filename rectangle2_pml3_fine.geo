// ============================================================
// rectangle2_pml3_fine.geo
// Fine mesh (h = 0.0050 m)
// Domain: x in [-3.0, 3.0], y in [-1.5, 3.0]
// Interior region: x in [-2.0, 2.0], y in [-1.5, 2.0]
// PML thickness: 1.0 m
// Element size: h = 0.0050 m
// ============================================================

// Element size
h = 0.005000;

// Corner points (counter-clockwise from bottom-left)
Point(1) = { -3.0,  -1.5, 0, h };
Point(2) = { 3.0,  -1.5, 0, h };
Point(3) = { 3.0,  3.0, 0, h };
Point(4) = { -3.0,  3.0, 0, h };

// Edges
Line(1) = {1, 2};  // bottom, y = -1.5 (reflecting boundary)
Line(2) = {2, 3};  // right
Line(3) = {3, 4};  // top
Line(4) = {4, 1};  // left

// Closed loop -> surface
Line Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

// Physical groups
Physical Line("bottom") = {1};    // reflecting boundary
Physical Line("right")  = {2};    // right (PML)
Physical Line("top")    = {3};    // top (PML)
Physical Line("left")   = {4};    // left (PML)
Physical Surface("domain") = {1}; // whole domain

// Mesh algorithm (Frontal-Delaunay: high-quality triangles)
Mesh.Algorithm = 6;
Mesh.RecombineAll = 0;
Mesh.CharacteristicLengthMin = 0.002500;
Mesh.CharacteristicLengthMax = 0.005000;
