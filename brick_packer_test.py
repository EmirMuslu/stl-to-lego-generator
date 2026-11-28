import trimesh
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 1. Generate the 3D voxel grid (Swap with trimesh.load('your_model.stl') later)
mesh = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
matrix = mesh.voxelized(pitch=1.5).fill().matrix

# 2. Slice a single 2D horizontal layer (the middle layer of the sphere)
z_layer = matrix.shape[2] // 2
layer = matrix[:, :, z_layer].copy()
raw_voxels = np.sum(layer)

# 3. Define our limited brick set: (width, height, color)
# Notice we include both orientations (e.g., 2x4 and 4x2)
BRICK_TYPES = [
    (4, 2, '#e63946'), # 2x4 Red
    (2, 4, '#e63946'), # 4x2 Red
    (2, 2, '#457b9d'), # 2x2 Blue
    (2, 1, '#2a9d8f'), # 1x2 Green
    (1, 2, '#2a9d8f'), # 2x1 Green
    (1, 1, '#f4a261'), # 1x1 Orange
]

# 4. Greedy Brick Packing Algorithm
placed_bricks = []
rows, cols = layer.shape

for r in range(rows):
    for c in range(cols):
        if not layer[r, c]:
            continue # Skip empty space or already-covered voxels
        
        # Try placing the largest possible brick first
        for w, h, color in BRICK_TYPES:
            if r + h <= rows and c + w <= cols:
                # Check if the entire footprint of the brick is solid (True)
                if np.all(layer[r:r+h, c:c+w]):
                    # Place the brick and mark those voxels as used (False)
                    placed_bricks.append((c, r, w, h, color))
                    layer[r:r+h, c:c+w] = False
                    break

# 5. Print the Trade-Off Metrics (Great data for your final report!)
print(f"Layer Z={z_layer} Summary:")
print(f"  Raw 1x1 voxels: {raw_voxels}")
print(f"  Packed bricks:  {len(placed_bricks)}")
print(f"  Brick reduction: {100 * (1 - len(placed_bricks)/raw_voxels):.1f}%")

# 6. Visualize the 2D Assembly Instruction for this layer
fig, ax = plt.subplots(figsize=(6, 6))
for (c, r, w, h, color) in placed_bricks:
    rect = patches.Rectangle((c, r), w, h, linewidth=1.5, edgecolor='black', facecolor=color)
    ax.add_patch(rect)

ax.set_xlim(0, cols)
ax.set_ylim(0, rows)
ax.set_aspect('equal')
ax.set_title(f"Layer {z_layer} Assembly ({len(placed_bricks)} bricks vs {raw_voxels} voxels)")
plt.grid(True, which='both', linestyle='--', alpha=0.3)
plt.show()