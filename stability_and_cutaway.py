import trimesh
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# 1. Generate 3D mesh & apply LEGO 5:6 aspect-ratio correction (Rule 4)
# Real LEGO 1x1 brick: 8mm wide x 9.6mm tall -> compress Z by 5/6 before voxelizing
mesh = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
mesh.apply_scale([1.0, 1.0, 5.0 / 6.0])

matrix = mesh.voxelized(pitch=1.5).fill().matrix
nx, ny, nz = matrix.shape
total_raw_voxels = np.sum(matrix)

# 2. Brick priorities for Even vs. Odd layers (Rule 1: Interlocking)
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

# 3. Pack all layers + run Overhang & Floating Brick Detection (Rule 2)
all_bricks = []  # (x, y, z, dx, dy, display_color, status)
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
                        # Check structural support on layer z - 1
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

# 4. Print Stability & Bill of Materials Report
total_bricks = len(all_bricks)
print("=== FULL 3D STABILITY & BOM REPORT ===")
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

# 5. Helper to build 3D brick polygons
def build_brick_collection(brick_list):
    faces = []
    face_colors = []
    for x, y, z, dx, dy, color, _ in brick_list:
        p = [
            [x, y, z], [x + dx, y, z], [x + dx, y + dy, z], [x, y + dy, z],
            [x, y, z + 1], [x + dx, y, z + 1], [x + dx, y + dy, z + 1], [x, y + dy, z + 1],
        ]
        brick_faces = [
            [p[0], p[1], p[2], p[3]],  # Bottom
            [p[4], p[5], p[6], p[7]],  # Top
            [p[0], p[1], p[5], p[4]],  # Front
            [p[2], p[3], p[7], p[6]],  # Back
            [p[0], p[3], p[7], p[4]],  # Left
            [p[1], p[2], p[6], p[5]],  # Right
        ]
        faces.extend(brick_faces)
        face_colors.extend([color] * 6)
    return Poly3DCollection(faces, facecolors=face_colors, edgecolors="black", linewidths=0.5)

# 6. Slice away the front half (y < mid) to expose the interior cross-section
cut_y = ny // 2
cutaway_bricks = [b for b in all_bricks if b[1] >= cut_y]

# 7. Side-by-side Full View + Interior Cutaway View
fig = plt.figure(figsize=(14, 7))

# Left Subplot: Full Exterior View
ax1 = fig.add_subplot(121, projection="3d")
ax1.add_collection3d(build_brick_collection(all_bricks))
ax1.set_xlim(0, nx)
ax1.set_ylim(0, ny)
ax1.set_zlim(0, nz)
ax1.set_box_aspect((nx, ny, nz * 1.2))  # Restore real LEGO brick height visually
ax1.set_title(f"Full 3D View ({total_bricks} Bricks)")

# Right Subplot: Sliced Interior View
ax2 = fig.add_subplot(122, projection="3d")
ax2.add_collection3d(build_brick_collection(cutaway_bricks))
ax2.set_xlim(0, nx)
ax2.set_ylim(0, ny)
ax2.set_zlim(0, nz)
ax2.set_box_aspect((nx, ny, nz * 1.2))
ax2.view_init(elev=15, azim=-85)  # Aim directly into the sliced cross-section
ax2.set_title(f"Interior Cutaway View (Sliced at Y = {cut_y})")

# Shared Legend
legend_items = [
    Patch(facecolor="#e63946", edgecolor="black", label="2x4 (Stable)"),
    Patch(facecolor="#457b9d", edgecolor="black", label="2x2 (Stable)"),
    Patch(facecolor="#2a9d8f", edgecolor="black", label="1x2 (Stable)"),
    Patch(facecolor="#ced4da", edgecolor="black", label="1x1 (Stable)"),
    Patch(facecolor="#ffe600", edgecolor="black", label="Overhang (<50% support)"),
    Patch(facecolor="#ff00ff", edgecolor="black", label="Floating (0% support)"),
]
fig.legend(handles=legend_items, loc="lower center", ncol=6, frameon=True)

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.show()