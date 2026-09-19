"""
create_mesh_fine.py
===================
Generate a refined FEM mesh with the same domain layout as
rectangle2_pml3_reordered.msh.

Workflow
  Step 1: write the Gmsh .geo file
  Step 2: mesh it with gmsh (called automatically if gmsh is on PATH,
          otherwise run
            gmsh rectangle2_pml3_fine.geo -2 -format msh2 -o rectangle2_pml3_fine.msh
          by hand and re-run this script)
  Step 3: renumber the nodes so that the boundary nodes on y = -1.5 come
          first, sorted by x (required by the FEM solver's C_offset logic)

Run:  python create_mesh_fine.py

Domain (identical to the original mesh)
  full domain : x in [-3, 3], y in [-1.5, 3]
  PML         : 1.0 m thick on both x sides and on the top (y) side
  interior    : x in [-2, 2], y in [-1.5, 2]
  reflecting boundary: y = -1.5 (bottom edge)

Element size
  original mesh : h ~ 0.010 m -> ~23 elements per wavelength at 1500 Hz
  refined mesh  : H_FINE (default 0.005 m -> ~46 elements per wavelength)

Approximate node counts / K,M assembly times
  h = 0.010 m -> ~313,000 nodes,   ~78 s
  h = 0.007 m -> ~630,000 nodes,  ~160 s
  h = 0.005 m -> ~1,250,000 nodes, ~320 s
  h = 0.003 m -> ~3,500,000 nodes, ~900 s
"""

import os
import subprocess
import pathlib

# =============================================================================
# User settings
# =============================================================================

# Target element size [m]
# 0.005 -> ~46 elements per wavelength (recommended balance)
# 0.007 -> ~33 elements per wavelength
H_FINE = 0.005

# Output file names (_reordered.msh is the final product)
GEO_FILE        = "rectangle2_pml3_fine.geo"
MSH_RAW_FILE    = "rectangle2_pml3_fine.msh"
MSH_REORDERED   = "rectangle2_pml3_fine_reordered.msh"

# True : only write the .geo file (run gmsh manually)
# False: call gmsh automatically (requires gmsh on PATH)
GEO_ONLY = False

# y coordinate of the boundary whose nodes are moved to the front
TARGET_Y  = -1.5
TOLERANCE = 1e-6

# =============================================================================
# Domain parameters (identical to the original mesh)
# =============================================================================
X_FULL_MIN = -3.0
X_FULL_MAX =  3.0
Y_FULL_MIN = -1.5
Y_FULL_MAX =  3.0

PML_THICKNESS = 1.0

# Interior (non-PML) region
X_INT_MIN = X_FULL_MIN + PML_THICKNESS   # -2.0
X_INT_MAX = X_FULL_MAX - PML_THICKNESS   #  2.0
Y_INT_MAX = Y_FULL_MAX - PML_THICKNESS   #  2.0

# Wavelength (for reporting only)
C    = 343.5
FREQ = 1500.0
LAM  = C / FREQ


# =============================================================================
# Step 1: write the .geo file
# =============================================================================

def write_geo(geo_path: str, h: float) -> None:
    """
    Write the Gmsh .geo file.

    Domain: x in [-3, 3], y in [-1.5, 3]
    Physical groups:
      "bottom" : y = -1.5 (reflecting surface)
      "domain" : the whole triangulated surface
    """
    # The PML uses the same element size as the interior (uniform mesh).
    # A coarser PML would be possible if needed.

    content = f"""// ============================================================
// rectangle2_pml3_fine.geo
// Refined mesh (h = {h:.4f} m)
// Domain  : x in [{X_FULL_MIN}, {X_FULL_MAX}], y in [{Y_FULL_MIN}, {Y_FULL_MAX}]
// Interior: x in [{X_INT_MIN}, {X_INT_MAX}], y in [{Y_FULL_MIN}, {Y_INT_MAX}]
// PML thickness: {PML_THICKNESS} m
// Element size : h = {h:.4f} m
// ============================================================

// element size
h = {h:.6f};

// corner points (counter-clockwise from bottom-left)
Point(1) = {{ {X_FULL_MIN},  {Y_FULL_MIN}, 0, h }};
Point(2) = {{ {X_FULL_MAX},  {Y_FULL_MIN}, 0, h }};
Point(3) = {{ {X_FULL_MAX},  {Y_FULL_MAX}, 0, h }};
Point(4) = {{ {X_FULL_MIN},  {Y_FULL_MAX}, 0, h }};

// edges
Line(1) = {{1, 2}};  // bottom y = {Y_FULL_MIN} (reflecting surface)
Line(2) = {{2, 3}};  // right
Line(3) = {{3, 4}};  // top
Line(4) = {{4, 1}};  // left

// closed loop -> surface
Line Loop(1) = {{1, 2, 3, 4}};
Plane Surface(1) = {{1}};

// physical groups
Physical Line("bottom") = {{1}};    // reflecting boundary
Physical Line("right")  = {{2}};    // right edge (PML)
Physical Line("top")    = {{3}};    // top edge (PML)
Physical Line("left")   = {{4}};    // left edge (PML)
Physical Surface("domain") = {{1}}; // whole domain

// mesh algorithm (Frontal-Delaunay: high-quality triangles)
Mesh.Algorithm = 6;
Mesh.RecombineAll = 0;
Mesh.CharacteristicLengthMin = {h * 0.5:.6f};
Mesh.CharacteristicLengthMax = {h:.6f};
"""
    with open(geo_path, "w") as f:
        f.write(content)
    print(f"[Step 1] wrote .geo file -> {geo_path}")
    print(f"         element size h = {h:.4f} m")
    print(f"         lambda/h = {LAM/h:.1f} elements per wavelength @ {FREQ:.0f} Hz")


# =============================================================================
# Step 2: mesh with gmsh
# =============================================================================

def run_gmsh(geo_path: str, msh_path: str) -> bool:
    """Call the gmsh command-line tool to generate the mesh."""
    cmd = ["gmsh", geo_path, "-2", "-format", "msh2", "-o", msh_path]
    print(f"\n[Step 2] running gmsh: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            print(f"         mesh written -> {msh_path}")
            return True
        else:
            print(f"[ERROR] gmsh failed:\n{result.stderr}")
            return False
    except FileNotFoundError:
        print("[ERROR] gmsh not found.")
        print("        Run the following manually:")
        print(f"        gmsh {geo_path} -2 -format msh2 -o {msh_path}")
        return False
    except subprocess.TimeoutExpired:
        print("[ERROR] gmsh timed out.")
        return False


# =============================================================================
# Step 3: move the y = -1.5 boundary nodes to the front of the node list
# =============================================================================

def reorder_msh(input_file: str, output_file: str,
                target_y: float = TARGET_Y, tol: float = TOLERANCE) -> None:
    """
    Write a .msh in which the nodes on y = target_y are numbered first,
    sorted by increasing x.  The FEM solver relies on this ordering to
    locate the boundary block (C_offset) in the global matrices.
    """
    print(f"\n[Step 3] reordering nodes: {input_file} -> {output_file}")

    with open(input_file, "r") as f:
        lines = f.readlines()

    # --- split the file into sections ---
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

    # --- read node coordinates into a dict ---
    nodes = {}
    node_order = []
    for line in nodes_lines[2:-1]:
        parts = line.strip().split()
        nid = int(parts[0])
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        nodes[nid] = (x, y, z)
        node_order.append(nid)

    # Extract the nodes on y = target_y and sort them by x
    target_nodes = [(nid, nodes[nid])
                    for nid in node_order
                    if abs(nodes[nid][1] - target_y) < tol]
    target_nodes.sort(key=lambda v: v[1][0])
    other_nodes  = [(nid, nodes[nid])
                    for nid in node_order
                    if abs(nodes[nid][1] - target_y) >= tol]

    print(f"         boundary nodes (y={target_y}): {len(target_nodes)}")
    print(f"         other nodes: {len(other_nodes)}")
    print(f"         total nodes: {len(target_nodes) + len(other_nodes)}")

    # Build the old -> new ID map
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

    # Renumber the element connectivity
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

    # Write the output file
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

    print(f"         reordered mesh -> {output_file}")


# =============================================================================
# Sanity check of the generated mesh
# =============================================================================

def check_mesh(msh_path: str) -> None:
    """Print basic statistics of the generated mesh."""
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
                if int(parts[1]) == 2:  # triangular element
                    num_tags = int(parts[2])
                    node_ids = [int(x) for x in parts[3+num_tags:]]
                    triangles.append(node_ids)
            i += n + 2
        else:
            i += 1

    # Edge-length statistics
    edge_lengths = []
    for tri in triangles[:100000]:
        pts = [nodes[n] for n in tri]
        for a, b in [(0,1),(1,2),(2,0)]:
            dx = pts[a][0]-pts[b][0]
            dy = pts[a][1]-pts[b][1]
            edge_lengths.append(np.sqrt(dx**2+dy**2))

    xs = [v[0] for v in nodes.values()]
    ys = [v[1] for v in nodes.values()]

    print(f"\n[Check] {msh_path}")
    print(f"  nodes       : {len(nodes):,}")
    print(f"  triangles   : {len(triangles):,}")
    print(f"  domain      : x=[{min(xs):.2f}, {max(xs):.2f}]  y=[{min(ys):.2f}, {max(ys):.2f}]")
    print(f"  edge length, mean : {np.mean(edge_lengths):.5f} m")
    print(f"  edge length, max  : {np.max(edge_lengths):.5f} m")
    print(f"  elements/wavelength: {LAM/np.mean(edge_lengths):.1f} (mean) / {LAM/np.max(edge_lengths):.1f} (min)")

    # Number of boundary nodes
    bnd_nodes = [nid for nid, (x, y) in nodes.items()
                 if abs(y - TARGET_Y) < TOLERANCE]
    print(f"  boundary nodes (y={TARGET_Y}): {len(bnd_nodes)}")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":

    print("=" * 60)
    print(f"  Refined mesh generation")
    print(f"  target element size: h = {H_FINE:.4f} m")
    print(f"  -> lambda/h ~ {LAM/H_FINE:.1f} elements per wavelength @ {FREQ:.0f} Hz")
    print(f"  (original mesh: h ~ 0.010 m -> lambda/h ~ {LAM/0.010:.1f})")
    print("=" * 60)

    # Step 1: write the .geo file
    write_geo(GEO_FILE, H_FINE)

    # Step 2: mesh with gmsh
    msh_ok = False
    if not GEO_ONLY:
        msh_ok = run_gmsh(GEO_FILE, MSH_RAW_FILE)
    else:
        print(f"\n[Step 2] skipped (GEO_ONLY = True)")
        print(f"         Run the following manually:")
        print(f"         gmsh {GEO_FILE} -2 -format msh2 -o {MSH_RAW_FILE}")

    # Step 3: reorder nodes
    if msh_ok or pathlib.Path(MSH_RAW_FILE).exists():
        reorder_msh(MSH_RAW_FILE, MSH_REORDERED)

        # Check the result
        if pathlib.Path(MSH_REORDERED).exists():
            check_mesh(MSH_REORDERED)
            print(f"\n[Done]  {MSH_REORDERED}")
            print(f"\n  Next step:")
            print(f"  set MESH_PATH in sim_config.py to:")
            print(f"    MESH_PATH = \"{MSH_REORDERED}\"")
    else:
        if not GEO_ONLY:
            print(f"\n  Only the .geo file was written: {GEO_FILE}")
            print(f"  Run gmsh manually, then re-run this script.")
