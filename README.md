# STL to LEGO Generator

A Python tool that converts 3D `.stl` mesh files into structurally grounded, buildable LEGO-style brick assemblies—complete with multi-pass greedy brick optimization, cross-layer seam bridging, automatic symmetry enforcement, 3-stage floating-brick auto-repair, STL-to-LEGO shape fidelity analysis, 3D cutaway visualization, and automated layer-by-layer PDF build instructions.

> **Current Working Version:** Always run **`stl_lego_generatorV2.py`**. The other `.py` scripts in the root directory are earlier development prototypes or experimental variants kept for reference and report benchmarks.

---

## Quick Start (How to Download & Run)

### 1. Clone the repository
```bash
git clone https://github.com/vanillla-frog/stl-to-lego-generator.git
cd stl-to-lego-generator
```

### 2. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the generator
```bash
python stl_lego_generatorV2.py
```

This prints the Engineering Report, Bill of Materials, and Shape Fidelity metrics in the terminal, exports a multi-page PDF manual into `instruction_pdf/`, and opens an interactive 3D full view + interior cutaway window.

---

## Changing the Model & Settings

Open **`stl_lego_generatorV2.py`** and edit the `# DEFAULT CLI SETTINGS` block at the top:

```python
MODELS_DIR = "stl_files"      # Directory of .stl files
STL_FILE = "Trophy_2.stl"     # Filename inside MODELS_DIR, or a full path to an .stl file
TARGET_SIZE = 24              # Longest side in LEGO studs (12–24 = fast, 48–64 = detailed)
ROTATE_X_90 = False           # Set True if a model loads lying flat on its back
EXPORT_INSTRUCTIONS = True    # Create instruction PDF using instruction_service.py
STAGGER_SEAMS = True          # Rule 5: Prioritize cross-layer seam bridging (running bond)
ENFORCE_SYMMETRY = True       # Rule 6: Mirror placements automatically on symmetric models
SYMMETRY_THRESHOLD = 0.95     # Min voxel overlap (0.0–1.0) to treat an axis as symmetric
FIX_FLOATING_BRICKS = True    # Rule 7: 3-stage floating repair (prune + anchor + seam-stitch)
```

Drop any new `.stl` file into `stl_files/` and update `STL_FILE` to test it.

---

## Using the Engine Programmatically (GUI & Benchmarks)

`stl_lego_generatorV2.py` exposes a single callable entry point, `generate_lego_model()`, so GUI modules and batch benchmark scripts can import the engine directly without triggering the CLI preview:

```python
from stl_lego_generatorV2 import generate_lego_model

result = generate_lego_model(
    stl_file="cup_p.stl",        # Filename in stl_files/ OR full file path
    target_size=24,
    stagger_seams=True,
    enforce_symmetry=True,
    fix_floating_bricks=True,
    export_instructions=True,
    show_3d=False,               # Disable Matplotlib popup for GUI / batch runs
    verbose=False,
)

print(result["total_bricks"], result["grounded_pct"], result["fidelity"])
```

The returned dictionary includes `grid_dims`, `raw_voxels`, `total_bricks`, `reduction_pct`, `grounded_pct`, `disconnected_islands`, `repair_stats`, `interlock_rate`, `stability_counts`, `bom`, `fidelity`, `pdf_path`, `all_bricks`, and `instruction_bricks`.

---

## Key Engine Features

* **5:6 LEGO Aspect-Ratio Voxelization:** Compensates for standard LEGO brick proportions (8 mm stud pitch vs. 9.6 mm brick height) and handles both watertight and non-watertight meshes safely.
* **9-Brick Catalog with Anti-Orphan Packing:** Packs `2x6`, `2x4`, `2x3`, `2x2`, `1x4`, `2x2L` (4 corner rotations), `1x3`, `1x2`, and `1x1` bricks while avoiding isolated `1x1` orphans.
* **Cross-Layer Seam Bridging (`STAGGER_SEAMS`):** Alternates brick orientation and scan direction across layers and prioritizes bricks that lock together at least two distinct bricks on `z - 1`.
* **Automatic Symmetry Enforcement (`ENFORCE_SYMMETRY`):** Measures X/Y mirror overlap on the voxel grid and mirrors brick placements automatically when overlap exceeds `SYMMETRY_THRESHOLD`.
* **3-Stage Floating-Brick Auto-Repair (`FIX_FLOATING_BRICKS`):**
  1. *Detached Voxel Pruning:* Removes stray STL voxel clusters disconnected from `z = 0`.
  2. *Overhang Anchoring:* Prioritizes bricks that anchor unsupported overhang voxels into vertically supported studs.
  3. *Post-BFS Seam-Stitching:* Dissolves any remaining floating bricks with grounded same-layer neighbors and re-packs the local patch across the seam to achieve 100% grounding without altering model geometry.
* **Shape Fidelity Metrics:** Samples 2,500 points on the original `.stl` surface to report Mean Surface Error (studs), 95th-percentile Hausdorff error (`HD95`), Overall Shape Fidelity (%), and watertight LEGO-to-STL Volume Ratio.

---

## Project Structure

### Active Core Files & Folders
| Path | Description |
| :--- | :--- |
| **`stl_lego_generatorV2.py`** | **Main working engine.** Callable `generate_lego_model()` pipeline covering voxelization, multi-pass brick packing, seam bridging, symmetry enforcement, 3-stage floating repair, BFS stability analysis, shape fidelity metrics, 3D cutaway plotting, and PDF export. |
| **`instruction_service.py`** | Standalone PDF export service called by `V2`. Generates a multi-page blueprint manual with a cover page, full BOM, per-step parts sidebar, stability alerts, and grayed-out ghost layers (`z - 1`). |
| **`stl_files/`** | Input directory storing the `.stl` 3D models used by the generator. |
| **`instruction_pdf/`** | Output directory where generated `<model>_instructions.pdf` build manuals are saved. |
| **`requirements.txt`** | Exact Python library versions needed to recreate the virtual environment. |

### Experiments & Early Prototypes
| Path | Description |
| :--- | :--- |
| `stl_lego_hollow.py` | Experimental hollow-shell variant using 3D binary erosion to carve out interior cores (kept for solid-vs-hollow structural comparison). |
| `stl_lego_generator.py` | Earlier V1 generator before the anti-orphan pass, `2x2L` corners, stability repair, and PDF instruction service. |
| `stability_and_cutaway.py` | Prototype script used to develop the 4-tier stability classifier and cutaway view. |
| `full_3d_packer.py` | Early 3D multi-layer brick-packing prototype. |
| `brick_packer_test.py` | Early 2D layer greedy brick-packing test. |
| `voxel_text.py` | Initial voxelization test script. |

---

## Stability Color Key (3D Viewer & PDF Manuals)
* **Standard Brick Colors:** Stable (`>= 50%` bottom stud support, grounded to `z = 0`).
* **Yellow (`#ffe600`):** Overhang warning (`< 50%` bottom support, still grounded).
* **Cyan (`#00e5ff`):** Hanging brick (no support below, held via clutch power from `z + 1`).
* **Magenta (`#ff00ff`):** Floating island (completely disconnected from the base layer in the BFS stud graph).