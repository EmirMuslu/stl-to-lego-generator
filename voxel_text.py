import trimesh
import numpy as np
import matplotlib.pyplot as plt

# 1. Create a built-in 3D test sphere
mesh = trimesh.creation.icosphere(subdivisions=3, radius=10.0)

# 2. Convert the 3D mesh into a filled voxel grid
# pitch = size of each voxel cube (bigger = blockier, smaller = more detailed)
voxel_grid = mesh.voxelized(pitch=1.5).fill()

# 3. Extract the 3D boolean matrix (True = solid, False = empty)
matrix = voxel_grid.matrix
print(f"Grid dimensions (X, Y, Z): {matrix.shape}")
print(f"Total 1x1 voxels: {np.sum(matrix)}")

# 4. Visualize the 3D grid
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.voxels(matrix, facecolors='red', edgecolor='black')
ax.set_title("Phase 1: Voxelized 3D Grid")
plt.show()