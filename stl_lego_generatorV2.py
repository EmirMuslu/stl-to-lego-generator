import os
import time
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import deque
from instruction_service import generate_instruction_pdf

# ================= USER SETTINGS =================
MODELS_DIR = "stl_files" # directory of .stl files
STL_FILE = "cup.stl"   # Put your .stl file in the same folder and type its name here
TARGET_SIZE = 24       # Longest side in LEGO studs (keep between 12 and 24 for fast preview). smaller values have less bricks and less details.
ROTATE_X_90 = False      # Set to True if your model loads lying flat on its back
EXPORT_INSTRUCTIONS = True # Create instruction PDF using instruction_service.py
STAGGER_SEAMS = True     # Rule 5: Prioritize cross-layer seam bridging (running bond)
ENFORCE_SYMMETRY = True   # Rule 6: Mirror placements automatically on symmetric models
SYMMETRY_THRESHOLD = 0.95 # Min voxel overlap (0.0–1.0) to treat an axis as symmetric
# =================================================

start_time = time.perf_counter()

# 1. Load the STL mesh safely
stl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODELS_DIR, STL_FILE)
mesh = trimesh.load(stl_path, force="mesh")
print(f"Loaded '{STL_FILE}' | Watertight: {mesh.is_watertight}")
if not mesh.is_watertight:
    print("  [!] Warning: Mesh has holes. Voxel filling may have minor artifacts.")

# Optional: stand the model upright if exported Y-up
if ROTATE_X_90:
    rot = trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
    mesh.apply_transform(rot)

# 2. Apply LEGO 5:6 aspect-ratio correction (Rule 4) & dynamic pitch scaling
mesh.apply_scale([1.0, 1.0, 5.0 / 6.0])
pitch = float(np.max(mesh.extents)) / TARGET_SIZE

voxel_grid = mesh.voxelized(pitch=pitch).fill()
matrix = voxel_grid.matrix
nx, ny, nz = matrix.shape
total_raw_voxels = int(np.sum(matrix))

if total_raw_voxels == 0:
    raise ValueError("Voxel matrix is empty. Try increasing TARGET_SIZE or checking the STL file.")

# 3. Master Brick Catalog: (name, shape_type, params, color)
# Rectangles use (w, l); "L" generates all 4 rotations of a 2x2 Corner Brick (3 studs)
BRICK_CATALOG = [
    ("2x6",  "rect", (2, 6), "#9b2226"),  # Dark Red (12 studs)
    ("2x4",  "rect", (2, 4), "#e63946"),  # Red      (8 studs)
    ("2x3",  "rect", (2, 3), "#f77f00"),  # Orange   (6 studs)
    ("2x2",  "rect", (2, 2), "#457b9d"),  # Blue     (4 studs)
    ("1x4",  "rect", (1, 4), "#2a9d8f"),  # Teal     (4 studs)
    ("2x2L", "L",    None,   "#9d4edd"),  # Purple   (3 studs - Corner Brick)
    ("1x3",  "rect", (1, 3), "#52b788"),  # Green    (3 studs)
    ("1x2",  "rect", (1, 2), "#8ecae6"),  # Sky Blue (2 studs)
    ("1x1",  "rect", (1, 1), "#ced4da"),  # Gray     (1 stud)
]

def make_rect(dx, dy):
    cells = tuple((i, j) for i in range(dx) for j in range(dy))
    verts = ((0, 0), (dx, 0), (dx, dy), (0, dy))
    return (dx, dy, cells, verts)

CORNER_SHAPES = [
    (2, 2, ((0, 0), (1, 0), (0, 1)), ((0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2))),
    (2, 2, ((0, 0), (1, 0), (1, 1)), ((0, 0), (2, 0), (2, 2), (1, 2), (1, 1), (0, 1))),
    (2, 2, ((0, 0), (0, 1), (1, 1)), ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (0, 2))),
    (2, 2, ((1, 0), (0, 1), (1, 1)), ((1, 0), (2, 0), (2, 2), (0, 2), (0, 1), (1, 1))),
]

EVEN_BRICKS, ODD_BRICKS = [], []
for name, kind, params, color in BRICK_CATALOG:
    if kind == "L":
        for shape in CORNER_SHAPES:
            EVEN_BRICKS.append((name, *shape, color))
        for shape in reversed(CORNER_SHAPES):
            ODD_BRICKS.append((name, *shape, color))
    else:
        w, l = params
        if w == l:
            EVEN_BRICKS.append((name, *make_rect(w, l), color))
            ODD_BRICKS.append((name, *make_rect(w, l), color))
        else:
            EVEN_BRICKS.extend([(name, *make_rect(l, w), color), (name, *make_rect(w, l), color)])
            ODD_BRICKS.extend([(name, *make_rect(w, l), color), (name, *make_rect(l, w), color)])


def creates_orphan(layer, x, y, cells):
    """Returns True if placing this brick strands an adjacent voxel as an isolated 1x1."""
    nx, ny = layer.shape
    brick_set = {(x + ox, y + oy) for ox, oy in cells}
    border_cells = set()

    for cx, cy in brick_set:
        for ax, ay in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= ax < nx and 0 <= ay < ny and layer[ax, ay] and (ax, ay) not in brick_set:
                border_cells.add((ax, ay))

    for bx, by in border_cells:
        has_neighbor = False
        for ax, ay in ((bx - 1, by), (bx + 1, by), (bx, by - 1), (bx, by + 1)):
            if 0 <= ax < nx and 0 <= ay < ny and layer[ax, ay] and (ax, ay) not in brick_set:
                has_neighbor = True
                break
        if not has_neighbor:
            return True
    return False

def bridges_seams(brick_id_grid, x, y, z, cells):
    """Returns True if placing this brick locks together >= 2 distinct bricks from layer z - 1."""
    if z == 0:
        return False
    below_ids = set()
    for ox, oy in cells:
        bid = brick_id_grid[x + ox, y + oy, z - 1]
        if bid != -1:
            below_ids.add(bid)
            if len(below_ids) >= 2:
                return True
    return False

def axis_symmetry_score(arr, axis):
    """Returns mirror IoU overlap (0.0 to 1.0) along the given grid axis."""
    flipped = np.flip(arr, axis=axis)
    union = np.count_nonzero(arr | flipped)
    return 1.0 if union == 0 else np.count_nonzero(arr & flipped) / union


def get_symmetric_group(x, y, bw, bh, cells, verts, nx, ny, sym_x, sym_y):
    """Returns (group, used_cells) for mirrored brick copies, or None if copies partially collide."""
    flips = [(False, False)]
    if sym_x:
        flips.append((True, False))
    if sym_y:
        flips.append((False, True))
    if sym_x and sym_y:
        flips.append((True, True))

    seen_footprints = set()
    group = []
    used_cells = set()

    for fx, fy in flips:
        mx = (nx - x - bw) if fx else x
        my = (ny - y - bh) if fy else y
        m_cells = tuple(
            ((bw - 1 - ox) if fx else ox, (bh - 1 - oy) if fy else oy)
            for ox, oy in cells
        )
        world_cells = frozenset((mx + ox, my + oy) for ox, oy in m_cells)

        if world_cells in seen_footprints:
            continue  # Brick sits centered on this axis (self-symmetric)
        if not used_cells.isdisjoint(world_cells):
            return None  # Partial collision across symmetry plane

        m_verts = tuple(
            ((bw - vx) if fx else vx, (bh - vy) if fy else vy)
            for vx, vy in verts
        )
        if fx ^ fy:
            m_verts = tuple(reversed(m_verts))

        seen_footprints.add(world_cells)
        used_cells.update(world_cells)
        group.append((mx, my, m_cells, m_verts))

    return group, used_cells

# 4A. Pack all layers & record brick IDs in a 3D grid (for graph building)
sym_x_score = axis_symmetry_score(matrix, axis=0)
sym_y_score = axis_symmetry_score(matrix, axis=1)
sym_x = ENFORCE_SYMMETRY and (sym_x_score >= SYMMETRY_THRESHOLD)
sym_y = ENFORCE_SYMMETRY and (sym_y_score >= SYMMETRY_THRESHOLD)

raw_bricks = []
brick_id_grid = np.full((nx, ny, nz), -1, dtype=int)
bom_counts = {name: 0 for name, _, _, _ in BRICK_CATALOG}

for z in range(nz):
    layer = matrix[:, :, z].copy()
    brick_priority = EVEN_BRICKS if z % 2 == 0 else ODD_BRICKS
    reverse_scan = STAGGER_SEAMS and (z % 2 == 1)

    # Pass tuple: (use_symmetry, require_bridge, avoid_orphans)
    pass_plan = []
    if sym_x or sym_y:
        if STAGGER_SEAMS and z > 0:
            pass_plan.append((True, True, True))
        pass_plan.extend([(True, False, True), (True, False, False)])

    if STAGGER_SEAMS and z > 0:
        pass_plan.append((False, True, True))
    pass_plan.extend([(False, False, True), (False, False, False)])

    for use_sym, require_bridge, avoid_orphans in pass_plan:
        if not np.any(layer):
            break  # Layer already 100% packed

        for name, bw, bh, cells, verts, color in brick_priority:
            if avoid_orphans and len(cells) == 1:
                continue
            ox0, oy0 = cells[0]

            x_iter = range(nx - bw, -1, -1) if reverse_scan else range(nx - bw + 1)
            y_iter = range(ny - bh, -1, -1) if reverse_scan else range(ny - bh + 1)

            for x in x_iter:
                for y in y_iter:
                    if not layer[x + ox0, y + oy0]:
                        continue
                    if not all(layer[x + ox, y + oy] for ox, oy in cells):
                        continue

                    if use_sym:
                        res = get_symmetric_group(x, y, bw, bh, cells, verts, nx, ny, sym_x, sym_y)
                        if res is None:
                            continue
                        group, used_cells = res
                        if not all(layer[cx, cy] for cx, cy in used_cells):
                            continue
                    else:
                        group = [(x, y, cells, verts)]
                        used_cells = {(x + ox, y + oy) for ox, oy in cells}

                    if require_bridge and not all(
                        bridges_seams(brick_id_grid, mx, my, z, m_cells)
                        for mx, my, m_cells, _ in group
                    ):
                        continue
                    if avoid_orphans and creates_orphan(layer, 0, 0, used_cells):
                        continue

                    for mx, my, m_cells, m_verts in group:
                        brick_id = len(raw_bricks)
                        raw_bricks.append({
                            "x": mx, "y": my, "z": z, "name": name,
                            "cells": m_cells, "verts": m_verts, "base_color": color
                        })
                        bom_counts[name] += 1
                        for ox, oy in m_cells:
                            layer[mx + ox, my + oy] = False
                            brick_id_grid[mx + ox, my + oy, z] = brick_id

# 4B. Rule 3: Build Vertical Stud Graph & Run BFS from Ground (z = 0)
num_bricks = len(raw_bricks)
adj = [set() for _ in range(num_bricks)]

for i, b in enumerate(raw_bricks):
    x, y, z = b["x"], b["y"], b["z"]
    if z + 1 < nz:
        for ox, oy in b["cells"]:
            above_id = brick_id_grid[x + ox, y + oy, z + 1]
            if above_id != -1:
                adj[i].add(above_id)
                adj[above_id].add(i)

# BFS starting from all base-layer bricks (z == 0)
grounded = [False] * num_bricks
queue = deque()
for i, b in enumerate(raw_bricks):
    if b["z"] == 0:
        grounded[i] = True
        queue.append(i)

while queue:
    curr = queue.popleft()
    for nxt in adj[curr]:
        if not grounded[nxt]:
            grounded[nxt] = True
            queue.append(nxt)

# Group any ungrounded bricks into distinct floating islands
ungrounded_visited = set()
island_sizes = []
for i in range(num_bricks):
    if not grounded[i] and i not in ungrounded_visited:
        q = deque([i])
        ungrounded_visited.add(i)
        size = 0
        while q:
            curr = q.popleft()
            size += 1
            for nxt in adj[curr]:
                if nxt not in ungrounded_visited:
                    ungrounded_visited.add(nxt)
                    q.append(nxt)
        island_sizes.append(size)

# Final 4-Tier Structural Classification (keeps 6-tuple format for Section 6)
all_bricks = []
instruction_bricks = []
stability_counts = {"stable": 0, "overhang": 0, "hanging": 0, "floating": 0}
single_stud_pivots = 0  # Grounded bricks held by only 1 stud total (can twist)

for i, b in enumerate(raw_bricks):
    x, y, z, cells = b["x"], b["y"], b["z"], b["cells"]
    n_studs = len(cells)

    bottom_studs = (
        sum(1 for ox, oy in cells if brick_id_grid[x + ox, y + oy, z - 1] != -1)
        if z > 0 else n_studs
    )
    top_studs = (
        sum(1 for ox, oy in cells if brick_id_grid[x + ox, y + oy, z + 1] != -1)
        if z + 1 < nz else 0
    )

    if not grounded[i]:
        status = "floating"
        display_color = "#ff00ff"  # Neon Magenta: truly detached
    elif z == 0:
        status = "stable"
        display_color = b["base_color"]
    elif bottom_studs == 0:
        status = "hanging"
        display_color = "#00e5ff"  # Cyan: hangs via clutch power from z + 1
    elif (bottom_studs / n_studs) < 0.5:
        status = "overhang"
        display_color = "#ffe600"  # Bright Yellow: <50% bottom support
    else:
        status = "stable"
        display_color = b["base_color"]

    if grounded[i] and z > 0 and (bottom_studs + top_studs) == 1:
        single_stud_pivots += 1

    all_bricks.append((x, y, z, b["verts"], display_color, status))
    instruction_bricks.append({
        "x": x, "y": y, "z": z, "name": b["name"],
        "cells": cells, "verts": b["verts"],
        "color": display_color, "status": status
    })
    stability_counts[status] += 1

elapsed_ms = (time.perf_counter() - start_time) * 1000
total_bricks = len(all_bricks)
avg_connections = sum(len(neighbors) for neighbors in adj) / total_bricks if total_bricks else 0

# Cross-layer interlocking metrics (evaluated on layers above baseplate z > 0)
bricks_above_base = 0
bridging_bricks = 0
exact_aligned_stacks = 0

for b in raw_bricks:
    x, y, z, cells = b["x"], b["y"], b["z"], b["cells"]
    if z == 0:
        continue
    bricks_above_base += 1
    below_ids = {
        brick_id_grid[x + ox, y + oy, z - 1]
        for ox, oy in cells
        if brick_id_grid[x + ox, y + oy, z - 1] != -1
    }
    if len(below_ids) >= 2:
        bridging_bricks += 1
    elif len(below_ids) == 1 and len(cells) > 1:
        b_below = raw_bricks[next(iter(below_ids))]
        curr_footprint = {(x + ox, y + oy) for ox, oy in cells}
        below_footprint = {(b_below["x"] + ox, b_below["y"] + oy) for ox, oy in b_below["cells"]}
        if curr_footprint == below_footprint:
            exact_aligned_stacks += 1

interlock_rate = (100 * bridging_bricks / bricks_above_base) if bricks_above_base else 0.0

# 5. Print Engineering Metrics, Graph Connectivity & BOM
print("\n=== STL TO LEGO ENGINEERING REPORT ===")
print(f"Processing time:           {elapsed_ms:.1f} ms")
print(f"Grid dimensions (X, Y, Z): {nx} x {ny} x {nz}")
print(f"Symmetry (X / Y):          X={sym_x_score*100:.1f}% ({'ON' if sym_x else 'OFF'}), Y={sym_y_score*100:.1f}% ({'ON' if sym_y else 'OFF'})")
print(f"Raw 1x1 voxels:            {total_raw_voxels}")
print(f"Total merged bricks:       {total_bricks} ({100 * (1 - total_bricks / total_raw_voxels):.1f}% reduction)")
print("\nGraph Connectivity & Structural Breakdown:")
print(f"  - Grounded bricks:              {sum(grounded)} / {total_bricks} ({100 * sum(grounded) / total_bricks:.1f}%)")
print(f"  - Disconnected islands:         {len(island_sizes)} {f'(sizes: {island_sizes})' if island_sizes else ''}")
print(f"  - Avg neighbor links / brick:   {avg_connections:.2f}")
print(f"  - Cross-layer bridging (z>0):   {bridging_bricks} / {bricks_above_base} ({interlock_rate:.1f}%)")
print(f"  - Exact un-staggered stacks:    {exact_aligned_stacks} (identical footprint over z-1)")
print(f"  - Single-stud pivot risks:      {single_stud_pivots} (held by only 1 stud total)")
print(f"  - Stable   (>=50% bottom):      {stability_counts['stable']} ({100 * stability_counts['stable'] / total_bricks:.1f}%)")
print(f"  - Overhang (<50% bottom):       {stability_counts['overhang']} [YELLOW]")
print(f"  - Hanging  (clutch from z+1):   {stability_counts['hanging']} [CYAN]")
print(f"  - Floating (detached island):   {stability_counts['floating']} [MAGENTA]")
print("\nBill of Materials:")
for brick_type, count in bom_counts.items():
    print(f"  - {brick_type}: {count:4d} ({100 * count / total_bricks:.1f}%)")

# 5B. Export Layer-by-Layer 2D Instruction Booklet (via instruction_service)
if EXPORT_INSTRUCTIONS:
    generate_instruction_pdf(
        instruction_bricks=instruction_bricks,
        grid_dims=(nx, ny, nz),
        brick_catalog=BRICK_CATALOG,
        bom_counts=bom_counts,
        model_name=STL_FILE,
    )

# 6. Build 3D Brick Geometry (supports both rectangles and L-shaped corner bricks)
def build_brick_collection(brick_list):
    faces = []
    face_colors = []
    for x, y, z, verts, color, _ in brick_list:
        bottom = [[x + vx, y + vy, z] for vx, vy in verts]
        top = [[x + vx, y + vy, z + 1] for vx, vy in verts]
        brick_faces = [bottom, top]
        n = len(verts)
        for i in range(n):
            j = (i + 1) % n
            brick_faces.append([bottom[i], bottom[j], top[j], top[i]])
        faces.extend(brick_faces)
        face_colors.extend([color] * len(brick_faces))
    return Poly3DCollection(faces, facecolors=face_colors, edgecolors="black", linewidths=0.45)

cut_x = nx // 2
cutaway_bricks = [b for b in all_bricks if b[0] >= cut_x]

# 7. Side-by-Side Full View & Interior Cutaway
fig = plt.figure(figsize=(14, 7))

ax1 = fig.add_subplot(121, projection="3d")
ax1.add_collection3d(build_brick_collection(all_bricks))
ax1.set_xlim(0, nx)
ax1.set_ylim(0, ny)
ax1.set_zlim(0, nz)
ax1.set_box_aspect((nx, ny, nz * 1.2))
ax1.set_title(f"{STL_FILE} — Full View ({total_bricks} Bricks)")

ax2 = fig.add_subplot(122, projection="3d")
ax2.add_collection3d(build_brick_collection(cutaway_bricks))
ax2.set_xlim(0, nx)
ax2.set_ylim(0, ny)
ax2.set_zlim(0, nz)
ax2.set_box_aspect((nx, ny, nz * 1.2))
ax2.view_init(elev=15, azim=175)
ax2.set_title(f"Interior Cutaway (Sliced at X = {cut_x})")

legend_items = [
    Patch(facecolor=color, edgecolor="black", label=name)
    for name, _, _, color in BRICK_CATALOG
] + [
    Patch(facecolor="#ffe600", edgecolor="black", label="Overhang (<50%)"),
    Patch(facecolor="#00e5ff", edgecolor="black", label="Hanging (Clutch Power)"),
    Patch(facecolor="#ff00ff", edgecolor="black", label="Floating Island"),
]
fig.legend(handles=legend_items, loc="lower center", ncol=6, frameon=True)

plt.tight_layout(rect=[0, 0.10, 1, 1])
plt.show()