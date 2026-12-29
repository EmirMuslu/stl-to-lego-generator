import os
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import binary_erosion

from instruction_service import generate_instruction_pdf
from ldraw_service import export_ldraw_model
from variety_service import diversify_bricks as run_variety_pass

# ================= DEFAULT CLI SETTINGS =================
MODELS_DIR = "stl_files"      # Directory of .stl files
STL_FILE = "cup_p.stl"        # Filename inside MODELS_DIR, or a full path to an .stl file
TARGET_SIZE = 24              # Longest side in LEGO studs (12-24 for fast preview)
ROTATE_X_90 = False           # Set to True if your model loads lying flat on its back
EXPORT_INSTRUCTIONS = True    # Create instruction PDF using instruction_service.py
STAGGER_SEAMS = True          # Rule 5: Prioritize cross-layer seam bridging (running bond)
ENFORCE_SYMMETRY = True       # Rule 6: Mirror placements automatically on symmetric models
SYMMETRY_THRESHOLD = 0.95     # Min voxel overlap (0.0-1.0) to treat an axis as symmetric
FIX_FLOATING_BRICKS = True    # Rule 7: 3-stage floating repair (prune + anchor + seam-stitch)
HOLLOW_INTERIOR = False       # Rule 8: Carve out unseen interior core via 3D erosion
WALL_THICKNESS = 2            # Shell wall thickness in studs when HOLLOW_INTERIOR=True (2 recommended)
DIVERSIFY_BRICKS = False      # Rule 9: Swap same-size neighbours for a mix of sizes (real parts only)
VARIETY_MAX_EXTRA = 0.10      # Max brick count growth allowed by Rule 9 (0.10 = +10%)
VARIETY_SEED = 7              # Same seed = same result; change it for a different mix
EXPORT_LDRAW = True           # Export .ldr CAD file for BrickLink Studio / LeoCAD
AI_AUTO_COLOR = False         # Use Gemini Vision to assign realistic LEGO colors
AI_COLOR_PROMPT = ""          # Optional style hint (max 50 words, e.g. "gold and black"; prompted in CLI if empty)
# ========================================================

# Master Brick Catalog: (name, shape_type, params, color)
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
for _name, _kind, _params, _color in BRICK_CATALOG:
    if _kind == "L":
        for _shape in CORNER_SHAPES:
            EVEN_BRICKS.append((_name, *_shape, _color))
        for _shape in reversed(CORNER_SHAPES):
            ODD_BRICKS.append((_name, *_shape, _color))
    else:
        _w, _l = _params
        if _w == _l:
            EVEN_BRICKS.append((_name, *make_rect(_w, _l), _color))
            ODD_BRICKS.append((_name, *make_rect(_w, _l), _color))
        else:
            EVEN_BRICKS.extend([(_name, *make_rect(_l, _w), _color), (_name, *make_rect(_w, _l), _color)])
            ODD_BRICKS.extend([(_name, *make_rect(_w, _l), _color), (_name, *make_rect(_l, _w), _color)])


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


def prune_detached_voxels(vox_matrix):
    """Keeps only voxels 6-connected (face-adjacent) to the base layer z = 0."""
    nx, ny, nz = vox_matrix.shape
    visited = np.zeros_like(vox_matrix, dtype=bool)
    q = deque()

    for x in range(nx):
        for y in range(ny):
            if vox_matrix[x, y, 0]:
                visited[x, y, 0] = True
                q.append((x, y, 0))

    if not q:
        return vox_matrix, 0

    while q:
        cx, cy, cz = q.popleft()
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx_, ny_, nz_ = cx + dx, cy + dy, cz + dz
            if 0 <= nx_ < nx and 0 <= ny_ < ny and 0 <= nz_ < nz:
                if vox_matrix[nx_, ny_, nz_] and not visited[nx_, ny_, nz_]:
                    visited[nx_, ny_, nz_] = True
                    q.append((nx_, ny_, nz_))

    pruned = int(np.count_nonzero(vox_matrix) - np.count_nonzero(visited))
    return visited, pruned


def compute_shape_fidelity(mesh, vox_matrix, n_samples=2500):
    """Computes surface-to-voxel fidelity metrics between the STL mesh and LEGO grid."""
    occ = np.argwhere(vox_matrix)
    if len(occ) == 0:
        return {"fidelity_pct": 0.0, "mean_err": 0.0, "p95_err": 0.0, "vol_ratio": None}

    # Extract only outer surface voxels (voxels with at least one empty 6-neighbor)
    padded = np.pad(vox_matrix, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1, 1:-1]
        & padded[:-2, 1:-1, 1:-1] & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1] & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2] & padded[1:-1, 1:-1, 2:]
    )
    surface_voxels = np.argwhere(vox_matrix & (~interior)).astype(float) + 0.5

    # Sample points on the original STL surface and align them to the voxel grid bounds
    rng_pts, _ = trimesh.sample.sample_surface(mesh, n_samples)
    mesh_min, mesh_max = mesh.bounds[0], mesh.bounds[1]
    mesh_span = np.where((mesh_max - mesh_min) > 1e-9, mesh_max - mesh_min, 1.0)

    vox_min = occ.min(axis=0).astype(float)
    vox_max = occ.max(axis=0).astype(float) + 1.0
    vox_span = vox_max - vox_min

    # Map STL surface points into voxel-grid coordinates
    stl_pts = (rng_pts - mesh_min) / mesh_span * vox_span + vox_min

    # Compute nearest-neighbor distance from each STL point to the LEGO outer surface
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(surface_voxels)
        dists, _ = tree.query(stl_pts, k=1)
    except ImportError:
        dists = np.empty(len(stl_pts), dtype=float)
        chunk = 250
        for i in range(0, len(stl_pts), chunk):
            diff = stl_pts[i:i + chunk, None, :] - surface_voxels[None, :, :]
            dists[i:i + chunk] = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))

    # Subtract 0.5 studs (half-voxel radius) clamped at 0 to measure true surface-to-surface error
    surface_err = np.maximum(0.0, dists - 0.5)
    mean_err = float(np.mean(surface_err))
    p95_err = float(np.percentile(surface_err, 95))
    diag = float(np.linalg.norm(vox_span))
    fidelity_pct = max(0.0, 100.0 * (1.0 - (mean_err / diag))) if diag > 0 else 0.0

    # Volume Ratio (V_lego / V_stl) on watertight meshes
    vol_ratio = None
    if mesh.is_watertight and mesh.volume > 1e-9:
        scale_factors = vox_span / mesh_span
        scaled_mesh_vol = float(mesh.volume * np.prod(scale_factors))
        lego_vol = float(len(occ))
        vol_ratio = lego_vol / scaled_mesh_vol

    return {
        "fidelity_pct": fidelity_pct,
        "mean_err": mean_err,
        "p95_err": p95_err,
        "vol_ratio": vol_ratio,
    }


def build_brick_id_grid(bricks, nx, ny, nz):
    grid = np.full((nx, ny, nz), -1, dtype=int)
    for bid, b in enumerate(bricks):
        bx, by, bz = b["x"], b["y"], b["z"]
        for ox, oy in b["cells"]:
            grid[bx + ox, by + oy, bz] = bid
    return grid


def compute_bfs_grounding(bricks, grid, nz):
    num_b = len(bricks)
    adj = [set() for _ in range(num_b)]
    for i, b in enumerate(bricks):
        bx, by, bz = b["x"], b["y"], b["z"]
        if bz + 1 < nz:
            for ox, oy in b["cells"]:
                above_id = grid[bx + ox, by + oy, bz + 1]
                if above_id != -1:
                    adj[i].add(above_id)
                    adj[above_id].add(i)

    grounded = [False] * num_b
    q = deque()
    for i, b in enumerate(bricks):
        if b["z"] == 0:
            grounded[i] = True
            q.append(i)

    while q:
        curr = q.popleft()
        for nxt in adj[curr]:
            if not grounded[nxt]:
                grounded[nxt] = True
                q.append(nxt)

    visited = set()
    island_sizes = []
    for i in range(num_b):
        if not grounded[i] and i not in visited:
            iq = deque([i])
            visited.add(i)
            size = 0
            while iq:
                curr = iq.popleft()
                size += 1
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        iq.append(nxt)
            island_sizes.append(size)

    return adj, grounded, island_sizes


def repack_local_patch(patch_cells, f_cells, anchor_cells, bottom_anchors, z, nx, ny, shapes):
    """Repacks a dissolved local patch, forcing floating cells to bridge into supported anchors."""
    min_x = min(cx for cx, _ in patch_cells)
    max_x = max(cx for cx, _ in patch_cells)
    min_y = min(cy for _, cy in patch_cells)
    max_y = max(cy for _, cy in patch_cells)

    sub_layer = np.zeros((nx, ny), dtype=bool)
    for cx, cy in patch_cells:
        sub_layer[cx, cy] = True

    rem_f = set(f_cells)
    new_bricks = []

    while rem_f:
        best_score = None
        best_pick = None

        for name, bw, bh, cells, verts, color in shapes:
            if len(cells) == 1:
                continue
            for x in range(min_x, max_x - bw + 2):
                for y in range(min_y, max_y - bh + 2):
                    if not all(sub_layer[x + ox, y + oy] for ox, oy in cells):
                        continue
                    world = [(x + ox, y + oy) for ox, oy in cells]
                    f_cov = sum(1 for c in world if c in rem_f)
                    if f_cov == 0:
                        continue
                    a_cov = sum(1 for c in world if c in anchor_cells)
                    if a_cov == 0:
                        continue
                    b_cov = sum(1 for c in world if c in bottom_anchors)
                    score = (
                        1 if (b_cov / len(cells)) >= 0.5 else 0,
                        1 if b_cov > 0 else 0,
                        f_cov,
                        0 if creates_orphan(sub_layer, x, y, cells) else 1,
                        len(cells),
                    )
                    if best_score is None or score > best_score:
                        best_score = score
                        best_pick = (name, x, y, cells, verts, color, world)

        if best_pick is None:
            return None

        name, x, y, cells, verts, color, world = best_pick
        new_bricks.append({
            "x": x, "y": y, "z": z, "name": name,
            "cells": cells, "verts": verts, "base_color": color
        })
        for cx, cy in world:
            sub_layer[cx, cy] = False
            rem_f.discard((cx, cy))

    for req_anchor, avoid_orph in ((True, True), (True, False), (False, True), (False, False)):
        if not np.any(sub_layer):
            break
        for name, bw, bh, cells, verts, color in shapes:
            if avoid_orph and len(cells) == 1:
                continue
            for x in range(min_x, max_x - bw + 2):
                for y in range(min_y, max_y - bh + 2):
                    if not all(sub_layer[x + ox, y + oy] for ox, oy in cells):
                        continue
                    if req_anchor and not any((x + ox, y + oy) in anchor_cells for ox, oy in cells):
                        continue
                    if avoid_orph and creates_orphan(sub_layer, x, y, cells):
                        continue
                    new_bricks.append({
                        "x": x, "y": y, "z": z, "name": name,
                        "cells": cells, "verts": verts, "base_color": color
                    })
                    for ox, oy in cells:
                        sub_layer[x + ox, y + oy] = False

    return new_bricks


def repair_floating_seams(raw_bricks, brick_id_grid, nx, ny, nz, even_shapes, odd_shapes):
    """Dissolves floating bricks with grounded same-layer neighbors and stitches them across seams."""
    repairs = 0
    for _ in range(50):
        _, grounded, _ = compute_bfs_grounding(raw_bricks, brick_id_grid, nz)
        floating_ids = [i for i, g in enumerate(grounded) if not g]
        if not floating_ids:
            break

        old_metric = (
            len(floating_ids),
            sum(len(raw_bricks[i]["cells"]) for i in floating_ids),
        )
        improved = False

        for fid in floating_ids:
            fb = raw_bricks[fid]
            z = fb["z"]
            if z == 0:
                continue

            layer_shapes = even_shapes if z % 2 == 0 else odd_shapes
            f_cells = {(fb["x"] + ox, fb["y"] + oy) for ox, oy in fb["cells"]}
            nbr_gids = set()
            for cx, cy in f_cells:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ax, ay = cx + dx, cy + dy
                    if 0 <= ax < nx and 0 <= ay < ny:
                        nb = brick_id_grid[ax, ay, z]
                        if nb != -1 and grounded[nb]:
                            nbr_gids.add(nb)

            if not nbr_gids:
                continue

            candidate_groups = [{fid, gid} for gid in sorted(nbr_gids)]
            if len(nbr_gids) > 1:
                candidate_groups.append({fid} | nbr_gids)

            for patch_ids in candidate_groups:
                patch_cells = {
                    (raw_bricks[bid]["x"] + ox, raw_bricks[bid]["y"] + oy)
                    for bid in patch_ids
                    for ox, oy in raw_bricks[bid]["cells"]
                }
                anchor_cells = set()
                bottom_anchors = set()
                for cx, cy in patch_cells:
                    b_below = brick_id_grid[cx, cy, z - 1]
                    if b_below != -1 and grounded[b_below]:
                        anchor_cells.add((cx, cy))
                        bottom_anchors.add((cx, cy))
                    if z + 1 < nz:
                        b_above = brick_id_grid[cx, cy, z + 1]
                        if b_above != -1 and grounded[b_above]:
                            anchor_cells.add((cx, cy))

                if not anchor_cells:
                    continue

                repacked = repack_local_patch(
                    patch_cells, f_cells, anchor_cells, bottom_anchors, z, nx, ny, layer_shapes
                )
                if not repacked:
                    continue

                test_bricks = [b for idx, b in enumerate(raw_bricks) if idx not in patch_ids] + repacked
                test_grid = build_brick_id_grid(test_bricks, nx, ny, nz)
                _, test_grounded, _ = compute_bfs_grounding(test_bricks, test_grid, nz)
                test_float_ids = [i for i, g in enumerate(test_grounded) if not g]
                new_metric = (
                    len(test_float_ids),
                    sum(len(test_bricks[i]["cells"]) for i in test_float_ids),
                )

                if new_metric < old_metric:
                    raw_bricks = test_bricks
                    brick_id_grid = test_grid
                    repairs += 1
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return raw_bricks, brick_id_grid, repairs


def build_brick_collection(brick_list):
    """Builds a Matplotlib Poly3DCollection for rectangles and L-shaped corner bricks."""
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


def plot_lego_preview(all_bricks, grid_dims, model_name, mode_label="Solid"):
    """Displays side-by-side Full View and Interior Cutaway 3D Matplotlib preview."""
    nx, ny, nz = grid_dims
    total_bricks = len(all_bricks)
    cut_x = nx // 2
    cutaway_bricks = [b for b in all_bricks if b[0] >= cut_x]

    fig = plt.figure(figsize=(14, 7))

    ax1 = fig.add_subplot(121, projection="3d")
    if all_bricks:
        ax1.add_collection3d(build_brick_collection(all_bricks), autolim=False)
    ax1.set_xlim(0, nx)
    ax1.set_ylim(0, ny)
    ax1.set_zlim(0, nz)
    ax1.set_box_aspect((nx, ny, nz * 1.2))
    ax1.set_title(f"{model_name} — {mode_label} ({total_bricks} Bricks)")

    ax2 = fig.add_subplot(122, projection="3d")
    if cutaway_bricks:
        ax2.add_collection3d(build_brick_collection(cutaway_bricks), autolim=False)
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


def generate_lego_model(
    stl_file,
    target_size=24,
    models_dir=MODELS_DIR,
    rotate_x_90=False,
    export_instructions=True,
    export_ldraw=True,
    stagger_seams=True,
    enforce_symmetry=True,
    symmetry_threshold=0.95,
    fix_floating_bricks=True,
    hollow_interior=False,
    wall_thickness=2,
    show_3d=True,
    verbose=True,
    ai_auto_color=AI_AUTO_COLOR,
    ai_color_prompt=AI_COLOR_PROMPT,
    diversify_bricks=DIVERSIFY_BRICKS,
    variety_max_extra=VARIETY_MAX_EXTRA,
    variety_seed=VARIETY_SEED,
):
    """
    Converts an STL mesh into a structurally validated LEGO brick assembly.

    Accepts either a filename inside `models_dir` or a full/relative path to an STL file.
    Returns a dictionary containing all structural metrics, BOM, fidelity stats, and brick data.
    """
    start_time = time.perf_counter()

    # 1. Load the STL mesh safely (supports both direct paths and MODELS_DIR filenames)
    if os.path.isfile(stl_file):
        stl_path = os.path.abspath(stl_file)
    else:
        stl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), models_dir, stl_file)

    model_name = os.path.basename(stl_path)
    mesh = trimesh.load(stl_path, force="mesh")

    if verbose:
        print(f"Loaded '{model_name}' | Watertight: {mesh.is_watertight}")
        if not mesh.is_watertight:
            print("  [!] Warning: Mesh has holes. Voxel filling may have minor artifacts.")

    # Optional: stand the model upright if exported Y-up
    if rotate_x_90:
        rot = trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
        mesh.apply_transform(rot)

    # 2. Apply LEGO 5:6 aspect-ratio correction (Rule 4) & dynamic pitch scaling
    mesh.apply_scale([1.0, 1.0, 5.0 / 6.0])
    pitch = float(np.max(mesh.extents)) / target_size

    voxel_grid = mesh.voxelized(pitch=pitch).fill()
    matrix = voxel_grid.matrix.copy()
    nx, ny, nz = matrix.shape
    solid_voxels = int(np.sum(matrix))

    if solid_voxels == 0:
        raise ValueError("Voxel matrix is empty. Try increasing target_size or checking the STL file.")

    # 2B. Optional Interior Hollowing via 3D Morphological Erosion (Rule 8)
    removed_voxels = 0
    if hollow_interior and wall_thickness > 0:
        structure = np.ones((3, 3, 3), dtype=bool)
        interior_core = binary_erosion(
            matrix,
            structure=structure,
            iterations=wall_thickness,
            border_value=0,  # Keeps outer boundary, roof, and ground base sealed
        )
        matrix = matrix & (~interior_core)
        removed_voxels = int(np.count_nonzero(interior_core))

    total_raw_voxels = int(np.count_nonzero(matrix))

    # 4A. Pack all layers & record brick IDs in a 3D grid (for graph building)
    pruned_voxels = 0
    if fix_floating_bricks:
        matrix, pruned_voxels = prune_detached_voxels(matrix)
        total_raw_voxels = int(np.count_nonzero(matrix))

    sym_x_score = axis_symmetry_score(matrix, axis=0)
    sym_y_score = axis_symmetry_score(matrix, axis=1)
    sym_x = enforce_symmetry and (sym_x_score >= symmetry_threshold)
    sym_y = enforce_symmetry and (sym_y_score >= symmetry_threshold)

    raw_bricks = []
    brick_id_grid = np.full((nx, ny, nz), -1, dtype=int)
    bom_counts = {name: 0 for name, _, _, _ in BRICK_CATALOG}
    anchored_overhang_bricks = 0

    for z in range(nz):
        layer = matrix[:, :, z].copy()
        brick_priority = EVEN_BRICKS if z % 2 == 0 else ODD_BRICKS
        reverse_scan = stagger_seams and (z % 2 == 1)

        has_below = matrix[:, :, z - 1] if z > 0 else np.ones((nx, ny), dtype=bool)
        has_above = matrix[:, :, z + 1] if z + 1 < nz else np.zeros((nx, ny), dtype=bool)
        vert_supported = has_below | has_above
        risk_mask = (
            (layer & (~vert_supported))
            if (fix_floating_bricks and z > 0)
            else np.zeros((nx, ny), dtype=bool)
        )

        # Pass tuple: (use_symmetry, anchor_mode, require_bridge, avoid_orphans)
        pass_plan = []
        if fix_floating_bricks and z > 0:
            if sym_x or sym_y:
                pass_plan.extend([
                    (True, "stable", False, True),
                    (True, "any",    False, True),
                ])
            pass_plan.extend([
                (False, "stable", False, True),
                (False, "any",    False, True),
                (False, "any",    False, False),
            ])

        if sym_x or sym_y:
            if stagger_seams and z > 0:
                pass_plan.append((True, None, True, True))
            pass_plan.extend([(True, None, False, True), (True, None, False, False)])

        if stagger_seams and z > 0:
            pass_plan.append((False, None, True, True))
        pass_plan.extend([(False, None, False, True), (False, None, False, False)])

        for use_sym, anchor_mode, require_bridge, avoid_orphans in pass_plan:
            if not np.any(layer):
                break
            if anchor_mode and not np.any(risk_mask):
                continue

            for name, bw, bh, cells, verts, color in brick_priority:
                if (avoid_orphans or anchor_mode) and len(cells) == 1:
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

                        if anchor_mode:
                            valid_anchor = True
                            for mx, my, m_cells, _ in group:
                                if not any(risk_mask[mx + ox, my + oy] for ox, oy in m_cells):
                                    valid_anchor = False
                                    break
                                if anchor_mode == "stable":
                                    below_cnt = sum(1 for ox, oy in m_cells if has_below[mx + ox, my + oy])
                                    if (below_cnt / len(m_cells)) < 0.5:
                                        valid_anchor = False
                                        break
                                else:
                                    if not any(vert_supported[mx + ox, my + oy] for ox, oy in m_cells):
                                        valid_anchor = False
                                        break
                            if not valid_anchor:
                                continue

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
                            if anchor_mode:
                                anchored_overhang_bricks += 1
                            for ox, oy in m_cells:
                                layer[mx + ox, my + oy] = False
                                risk_mask[mx + ox, my + oy] = False
                                brick_id_grid[mx + ox, my + oy, z] = brick_id

    # 4B. Post-BFS Seam-Stitch Repair & Final Connectivity
    stitched_repairs = 0
    if fix_floating_bricks:
        raw_bricks, brick_id_grid, stitched_repairs = repair_floating_seams(
            raw_bricks, brick_id_grid, nx, ny, nz, EVEN_BRICKS, ODD_BRICKS
        )

    # 4C. Optional Brick Variety Pass (Rule 9)
    variety_stats = None
    if diversify_bricks:
        raw_bricks, variety_stats = run_variety_pass(
            raw_bricks, (nx, ny, nz), EVEN_BRICKS, sym_x, sym_y,
            max_extra=variety_max_extra, seed=variety_seed,
        )
        brick_id_grid = build_brick_id_grid(raw_bricks, nx, ny, nz)

    bom_counts = {name: 0 for name, _, _, _ in BRICK_CATALOG}
    for b in raw_bricks:
        bom_counts[b["name"]] += 1

    adj, grounded, island_sizes = compute_bfs_grounding(raw_bricks, brick_id_grid, nz)

    # Final 4-Tier Structural Classification (keeps 6-tuple format for 3D viewer)
    all_bricks = []
    instruction_bricks = []
    stability_counts = {"stable": 0, "overhang": 0, "hanging": 0, "floating": 0}
    single_stud_pivots = 0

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
    grounded_count = sum(grounded)
    reduction_pct = 100.0 * (1.0 - total_bricks / solid_voxels) if solid_voxels else 0.0
    grounded_pct = 100.0 * grounded_count / total_bricks if total_bricks else 0.0
    stable_pct = 100.0 * stability_counts["stable"] / total_bricks if total_bricks else 0.0
    avg_connections = sum(len(neighbors) for neighbors in adj) / total_bricks if total_bricks else 0.0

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

    interlock_rate = (100.0 * bridging_bricks / bricks_above_base) if bricks_above_base else 0.0
    fidelity = compute_shape_fidelity(mesh, matrix)
    is_hollow = hollow_interior and wall_thickness > 0
    mode_label = f"Hollow ({wall_thickness}-stud wall)" if is_hollow else "Solid"

    # 5. Print Engineering Report
    if verbose:
        print(f"\n=== STL TO LEGO ENGINEERING REPORT [{mode_label}] ===")
        print(f"Processing time:           {elapsed_ms:.1f} ms")
        print(f"Grid dimensions (X, Y, Z): {nx} x {ny} x {nz}")
        print(f"Symmetry (X / Y):          X={sym_x_score*100:.1f}% ({'ON' if sym_x else 'OFF'}), Y={sym_y_score*100:.1f}% ({'ON' if sym_y else 'OFF'})")
        if is_hollow:
            print(f"Original solid voxels:     {solid_voxels}")
            print(f"Core voxels removed:       {removed_voxels} ({100.0 * removed_voxels / solid_voxels:.1f}% volume saved)")
            print(f"Remaining shell voxels:    {total_raw_voxels}")
            print(f"Total merged bricks:       {total_bricks} ({reduction_pct:.1f}% reduction vs. solid)")
        else:
            print(f"Raw 1x1 voxels:            {total_raw_voxels}")
            print(f"Total merged bricks:       {total_bricks} ({reduction_pct:.1f}% reduction)")
        print("\nGraph Connectivity & Structural Breakdown:")
        print(f"  - Grounded bricks:              {grounded_count} / {total_bricks} ({grounded_pct:.1f}%)")
        print(f"  - Disconnected islands:         {len(island_sizes)} {f'(sizes: {island_sizes})' if island_sizes else ''}")
        print(f"  - Floating auto-repair:         pruned={pruned_voxels} voxels, anchored={anchored_overhang_bricks} bricks, stitched={stitched_repairs} patches")
        print(f"  - Avg neighbor links / brick:   {avg_connections:.2f}")
        print(f"  - Cross-layer bridging (z>0):   {bridging_bricks} / {bricks_above_base} ({interlock_rate:.1f}%)")
        print(f"  - Exact un-staggered stacks:    {exact_aligned_stacks} (identical footprint over z-1)")
        print(f"  - Single-stud pivot risks:      {single_stud_pivots} (held by only 1 stud total)")
        print(f"  - Stable   (>=50% bottom):      {stability_counts['stable']} ({stable_pct:.1f}%)")
        print(f"  - Overhang (<50% bottom):       {stability_counts['overhang']} [YELLOW]")
        print(f"  - Hanging  (clutch from z+1):   {stability_counts['hanging']} [CYAN]")
        print(f"  - Floating (detached island):   {stability_counts['floating']} [MAGENTA]")
        if variety_stats:
            print(f"  - Brick variety pass:           {variety_stats['swaps']} swaps, same-size contacts "
                  f"{variety_stats['repeats_before']} -> {variety_stats['repeats_after']}, "
                  f"bricks {variety_stats['bricks_before']} -> {variety_stats['bricks_after']}")
        print("\nBill of Materials:")
        for brick_type, count in bom_counts.items():
            pct = (100.0 * count / total_bricks) if total_bricks else 0.0
            print(f"  - {brick_type}: {count:4d} ({pct:.1f}%)")
        print("\nShape Fidelity (vs. Original STL):")
        print(f"  - Overall shape fidelity:       {fidelity['fidelity_pct']:.2f}%")
        print(f"  - Mean surface error:           {fidelity['mean_err']:.3f} studs")
        print(f"  - 95th-percentile error (HD95): {fidelity['p95_err']:.3f} studs")
        if fidelity["vol_ratio"] is not None:
            print(f"  - Volume ratio (LEGO / STL):    {fidelity['vol_ratio']:.2f}x (watertight)")
        else:
            print("  - Volume ratio (LEGO / STL):    N/A (non-watertight mesh)")

    # 5A. Optional AI Semantic Coloring (via color_service)
    ai_color_plan = None
    if ai_auto_color:
        from color_service import apply_ai_colors
        ai_color_plan = apply_ai_colors(
            instruction_bricks,
            matrix,
            os.path.basename(stl_path),
            custom_prompt=ai_color_prompt,
        )
        if ai_color_plan is not None:
            for idx, ib in enumerate(instruction_bricks):
                if "color_hex" in ib:
                    ib["color"] = ib["color_hex"]
                    x, y, z, verts, _, status = all_bricks[idx]
                    all_bricks[idx] = (x, y, z, verts, ib["color_hex"], status)

    # 5B. Export Layer-by-Layer 2D Instruction Booklet (via instruction_service)
    pdf_path = None
    if export_instructions:
        pdf_path = generate_instruction_pdf(
            instruction_bricks=instruction_bricks,
            grid_dims=(nx, ny, nz),
            brick_catalog=BRICK_CATALOG,
            bom_counts=bom_counts,
            model_name=model_name,
        )

    # 5C. Export LDraw CAD File (via ldraw_service)
    ldr_path = None
    if export_ldraw:
        ldr_path = export_ldraw_model(
            instruction_bricks=instruction_bricks,
            model_name=model_name,
        )

    # 6 & 7. Optional 3D Preview
    if show_3d:
        plot_lego_preview(all_bricks, (nx, ny, nz), model_name, mode_label=mode_label)

    return {
        "model_name": model_name,
        "stl_path": stl_path,
        "watertight": bool(mesh.is_watertight),
        "mode_label": mode_label,
        "hollow": {
            "enabled": is_hollow,
            "wall_thickness": wall_thickness if is_hollow else 0,
            "solid_voxels": solid_voxels,
            "removed_voxels": removed_voxels,
            "volume_saved_pct": (100.0 * removed_voxels / solid_voxels) if solid_voxels else 0.0,
        },
        "elapsed_ms": elapsed_ms,
        "grid_dims": (nx, ny, nz),
        "symmetry": {
            "x_score": sym_x_score,
            "y_score": sym_y_score,
            "x_active": sym_x,
            "y_active": sym_y,
        },
        "raw_voxels": total_raw_voxels,
        "total_bricks": total_bricks,
        "reduction_pct": reduction_pct,
        "grounded_bricks": grounded_count,
        "grounded_pct": grounded_pct,
        "disconnected_islands": len(island_sizes),
        "island_sizes": island_sizes,
        "repair_stats": {
            "pruned_voxels": pruned_voxels,
            "anchored_bricks": anchored_overhang_bricks,
            "stitched_patches": stitched_repairs,
        },
        "variety": variety_stats,
        "avg_connections": avg_connections,
        "bridging_bricks": bridging_bricks,
        "bricks_above_base": bricks_above_base,
        "interlock_rate": interlock_rate,
        "exact_aligned_stacks": exact_aligned_stacks,
        "single_stud_pivots": single_stud_pivots,
        "stability_counts": stability_counts,
        "stable_pct": stable_pct,
        "bom": bom_counts,
        "fidelity": fidelity,
        "pdf_path": pdf_path,
        "ldr_path": ldr_path,
        "all_bricks": all_bricks,
        "instruction_bricks": instruction_bricks,
    }


if __name__ == "__main__":
    custom_color_prompt = AI_COLOR_PROMPT

    if AI_AUTO_COLOR and not custom_color_prompt:
        ans = input("Add custom AI color/style instructions? (y/N): ").strip().lower()
        if ans in ("y", "yes"):
            hint = input("Custom instructions (max 50 words): ").strip()
            if hint:
                custom_color_prompt = " ".join(hint.split()[:50])

    generate_lego_model(
        stl_file=STL_FILE,
        target_size=TARGET_SIZE,
        models_dir=MODELS_DIR,
        rotate_x_90=ROTATE_X_90,
        export_instructions=EXPORT_INSTRUCTIONS,
        stagger_seams=STAGGER_SEAMS,
        enforce_symmetry=ENFORCE_SYMMETRY,
        symmetry_threshold=SYMMETRY_THRESHOLD,
        fix_floating_bricks=FIX_FLOATING_BRICKS,
        hollow_interior=HOLLOW_INTERIOR,
        wall_thickness=WALL_THICKNESS,
        show_3d=True,
        verbose=True,
        export_ldraw=EXPORT_LDRAW,
        ai_auto_color=AI_AUTO_COLOR,
        ai_color_prompt=custom_color_prompt,
        diversify_bricks=DIVERSIFY_BRICKS,
        variety_max_extra=VARIETY_MAX_EXTRA,
        variety_seed=VARIETY_SEED,
    )