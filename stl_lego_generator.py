import time
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ================= USER SETTINGS =================
STL_FILE = "petronas-towers-by-miniworld-3d.stl"   # Put your .stl file in the same folder and type its name here
TARGET_SIZE = 64         # Longest side in LEGO studs (keep between 12 and 24 for fast preview)
ROTATE_X_90 = False      # Set to True if your model loads lying flat on its back
# =================================================

start_time = time.perf_counter()

# 1. Load the STL mesh safely
mesh = trimesh.load(STL_FILE, force="mesh")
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

# 3. Brick priorities for Even vs. Odd layers (Rule 1: Interlocking)
EVEN_BRICKS = [
    ("2x4", 4, 2, "#e63946"),  # Red
    ("2x4", 2, 4, "#e63946"),
    ("2x2", 2, 2, "#457b9d"),  # Blue
    ("1x2", 2, 1, "#2a9d8f"),  # Green
    ("1x2", 1, 2, "#2a9d8f"),
    ("1x1", 1, 1, "#ced4da"),  # Light Gray
]

ODD_BRICKS = [
    ("2x4", 2, 4, "#e63946"),  # Vertical first
    ("2x4", 4, 2, "#e63946"),
    ("2x2", 2, 2, "#457b9d"),
    ("1x2", 1, 2, "#2a9d8f"),  # Vertical first
    ("1x2", 2, 1, "#2a9d8f"),
    ("1x1", 1, 1, "#ced4da"),
]

# 4. Pack all layers + Overhang & Floating Brick Detection (Rule 2)
all_bricks = []
bom_counts = {"2x4": 0, "2x2": 0, "1x2": 0, "1x1": 0}
stability_counts = {"stable": 0, "overhang": 0, "floating": 0}

for z in range(nz):
    layer = matrix[:, :, z].copy()
    brick_priority = EVEN_BRICKS if z % 2 == 0 else ODD_BRICKS

    for x in range(nx):
        for y in range(ny):
            if not layer[x, y]:
                continue

            for name, dx, dy, color in brick_priority:
                if x + dx <= nx and y + dy <= ny:
                    if np.all(layer[x : x + dx, y : y + dy]):
                        if z == 0:
                            status = "stable"
                            display_color = color
                        else:
                            support_footprint = matrix[x : x + dx, y : y + dy, z - 1]
                            support_ratio = np.sum(support_footprint) / (dx * dy)

                            if support_ratio == 0:
                                status = "floating"
                                display_color = "#ff00ff"  # Neon Magenta
                            elif support_ratio < 0.5:
                                status = "overhang"
                                display_color = "#ffe600"  # Bright Yellow
                            else:
                                status = "stable"
                                display_color = color

                        all_bricks.append((x, y, z, dx, dy, display_color, status))
                        bom_counts[name] += 1
                        stability_counts[status] += 1
                        layer[x : x + dx, y : y + dy] = False
                        break

elapsed_ms = (time.perf_counter() - start_time) * 1000
total_bricks = len(all_bricks)

# 5. Print Engineering Metrics & BOM
print("\n=== STL TO LEGO ENGINEERING REPORT ===")
print(f"Processing time:           {elapsed_ms:.1f} ms")
print(f"Grid dimensions (X, Y, Z): {nx} x {ny} x {nz}")
print(f"Raw 1x1 voxels:            {total_raw_voxels}")
print(f"Total merged bricks:       {total_bricks} ({100 * (1 - total_bricks / total_raw_voxels):.1f}% reduction)")
print("\nStability Breakdown:")
print(f"  - Stable   (>=50% support): {stability_counts['stable']} ({100 * stability_counts['stable'] / total_bricks:.1f}%)")
print(f"  - Overhang (<50% support):  {stability_counts['overhang']} [YELLOW]")
print(f"  - Floating (0% support):    {stability_counts['floating']} [MAGENTA]")
print("\nBill of Materials:")
for brick_type, count in bom_counts.items():
    print(f"  - {brick_type}: {count}")

# 6. Build 3D Brick Geometry
def build_brick_collection(brick_list):
    faces = []
    face_colors = []
    for x, y, z, dx, dy, color, _ in brick_list:
        p = [
            [x, y, z], [x + dx, y, z], [x + dx, y + dy, z], [x, y + dy, z],
            [x, y, z + 1], [x + dx, y, z + 1], [x + dx, y + dy, z + 1], [x, y + dy, z + 1],
        ]
        brick_faces = [
            [p[0], p[1], p[2], p[3]],
            [p[4], p[5], p[6], p[7]],
            [p[0], p[1], p[5], p[4]],
            [p[2], p[3], p[7], p[6]],
            [p[0], p[3], p[7], p[4]],
            [p[1], p[2], p[6], p[5]],
        ]
        faces.extend(brick_faces)
        face_colors.extend([color] * 6)
    return Poly3DCollection(faces, facecolors=face_colors, edgecolors="black", linewidths=0.45)

cut_y = ny // 2
cutaway_bricks = [b for b in all_bricks if b[1] >= cut_y]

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
ax2.view_init(elev=15, azim=-85)
ax2.set_title(f"Interior Cutaway (Sliced at Y = {cut_y})")

legend_items = [
    Patch(facecolor="#e63946", edgecolor="black", label="2x4 (Stable)"),
    Patch(facecolor="#457b9d", edgecolor="black", label="2x2 (Stable)"),
    Patch(facecolor="#2a9d8f", edgecolor="black", label="1x2 (Stable)"),
    Patch(facecolor="#ced4da", edgecolor="black", label="1x1 (Stable)"),
    Patch(facecolor="#ffe600", edgecolor="black", label="Overhang (<50%)"),
    Patch(facecolor="#ff00ff", edgecolor="black", label="Floating (0%)"),
]
fig.legend(handles=legend_items, loc="lower center", ncol=6, frameon=True)

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.show()