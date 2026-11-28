import trimesh
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# 1. Generate the 3D voxel matrix (X, Y, Z)
mesh = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
matrix = mesh.voxelized(pitch=1.5).fill().matrix
nx, ny, nz = matrix.shape
total_raw_voxels = np.sum(matrix)

# 2. Define brick priorities for Even vs. Odd layers (Interlocking Rule)
EVEN_BRICKS = [
    ("2x4", 4, 2, "#e63946"),
    ("2x4", 2, 4, "#e63946"),
    ("2x2", 2, 2, "#457b9d"),
    ("1x2", 2, 1, "#2a9d8f"),
    ("1x2", 1, 2, "#2a9d8f"),
    ("1x1", 1, 1, "#f4a261"),
]

ODD_BRICKS = [
    ("2x4", 2, 4, "#e63946"),  # Vertical orientation prioritized first
    ("2x4", 4, 2, "#e63946"),
    ("2x2", 2, 2, "#457b9d"),
    ("1x2", 1, 2, "#2a9d8f"),  # Vertical orientation prioritized first
    ("1x2", 2, 1, "#2a9d8f"),
    ("1x1", 1, 1, "#f4a261"),
]

# 3. Loop through ALL Z-layers from bottom (0) to top (nz - 1)
all_bricks = []  # Stores (x, y, z, dx, dy, color)
bom_counts = {"2x4": 0, "2x2": 0, "1x2": 0, "1x1": 0}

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
                        all_bricks.append((x, y, z, dx, dy, color))
                        bom_counts[name] += 1
                        layer[x : x + dx, y : y + dy] = False
                        break

# 4. Print the Complete 3D Bill of Materials
print("=== FULL 3D MODEL SUMMARY ===")
print(f"Total layers stacked: {nz}")
print(f"Raw 1x1 voxels:       {total_raw_voxels}")
print(f"Total merged bricks:  {len(all_bricks)}")
print(f"Overall reduction:    {100 * (1 - len(all_bricks) / total_raw_voxels):.1f}%")
print("\nBill of Materials (Inventory):")
for brick_type, count in bom_counts.items():
    print(f"  - {brick_type} bricks: {count}")

# 5. Render the stacked 3D bricks
faces = []
face_colors = []

for x, y, z, dx, dy, color in all_bricks:
    # 8 corners of a single brick of size (dx, dy, 1)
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

fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection="3d")
poly = Poly3DCollection(faces, facecolors=face_colors, edgecolors="black", linewidths=0.6)
ax.add_collection3d(poly)

ax.set_xlim(0, nx)
ax.set_ylim(0, ny)
ax.set_zlim(0, nz)
ax.set_box_aspect((nx, ny, nz))
ax.set_title(f"Full 3D Stacked Model ({len(all_bricks)} Total Bricks)")
plt.show()