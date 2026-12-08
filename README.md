# STL to LEGO Generator

A Python tool that converts 3D `.stl` mesh files into structurally grounded, buildable LEGO-style brick assemblies—complete with multi-pass greedy brick optimization, cross-layer seam bridging, automatic symmetry enforcement, 3-stage floating-brick auto-repair, STL-to-LEGO shape fidelity analysis, 3D cutaway visualization, and automated layer-by-layer PDF build instructions.

> **Current Working Version:** Always run **`stl_lego_generatorV2.py`**. The other `.py` scripts in the root directory are earlier development prototypes or experimental variants kept for reference and report benchmarks.

---

## Quick Start (How to Download & Run)

### 1. Clone the repository
```bash
git clone https://github.com/EmirMuslu/stl-to-lego-generator.git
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
EXPORT_LDRAW = True           # Export .ldr CAD file for BrickLink Studio / LeoCAD
AI_AUTO_COLOR = False         # Use Gemini Vision to assign realistic LEGO colors
AI_COLOR_PROMPT = ""          # Optional style hint (max 50 words; prompted in CLI if empty)
```

Drop any new `.stl` file into `stl_files/` and update `STL_FILE` to test it.

---

## Key Engine Features

- **5:6 LEGO Aspect-Ratio Voxelization:** Compensates for standard LEGO brick proportions (8 mm stud pitch vs. 9.6 mm brick height) and handles both watertight and non-watertight meshes safely.
- **9-Brick Catalog with Anti-Orphan Packing:** Packs `2x6`, `2x4`, `2x3`, `2x2`, `1x4`, `2x2L` (4 corner rotations), `1x3`, `1x2`, and `1x1` bricks while avoiding isolated `1x1` orphans.
- **Cross-Layer Seam Bridging (`STAGGER_SEAMS`):** Alternates brick orientation and scan direction across layers and prioritizes bricks that lock together at least two distinct bricks on `z - 1`.
- **Automatic Symmetry Enforcement (`ENFORCE_SYMMETRY`):** Measures X/Y mirror overlap on the voxel grid and mirrors brick placements automatically when overlap exceeds `SYMMETRY_THRESHOLD`.
- **3-Stage Floating-Brick Auto-Repair (`FIX_FLOATING_BRICKS`):**
  1. *Detached Voxel Pruning:* Removes stray STL voxel clusters disconnected from `z = 0`.
  2. *Overhang Anchoring:* Prioritizes bricks that anchor unsupported overhang voxels into vertically supported studs.
  3. *Post-BFS Seam-Stitching:* Dissolves any remaining floating bricks with grounded same-layer neighbors and re-packs the local patch across the seam to achieve 100% grounding without altering model geometry.
- **Shape Fidelity Metrics:** Samples 2,500 points on the original `.stl` surface to report Mean Surface Error (studs), 95th-percentile Hausdorff error (`HD95`), Overall Shape Fidelity (%), and watertight LEGO-to-STL Volume Ratio.
- **Optional Hollow-Shell Interior Carving (`HOLLOW_INTERIOR`):** Applies 3D binary erosion (`scipy.ndimage.binary_erosion`) to carve out enclosed interior cores while preserving a structural outer shell (`WALL_THICKNESS`), cutting brick count and real-world part cost on dense models.
* **Basic AI Semantic Auto-Coloring (`color_service.py` — Off by Default):** Optional lightweight vision pass powered by the **Gemini API** (using Flash-Lite / Flash vision models) to identify the 3D model and assign basic vertical LEGO color zones across `.ldr`, PDF, and 3D preview outputs. Disabled by default via `AI_AUTO_COLOR = False`; requires a local `GEMINI_API_KEY` in `.env` and gracefully falls back to diagnostic brick colors when offline or unconfigured.
* **Automated Benchmarking & Trade-Off Analysis:** Evaluates multi-model generalization, resolution scaling (16–36 studs), baseline vs. rule-guided structural impact, and solid vs. hollow interior trade-offs with CSV export. 
---

## BrickLink Studio & LDraw CAD Export (`ldraw_service.py`)

When `EXPORT_LDRAW = True` is enabled, the generator exports the finished brick assembly as a standard **LDraw (`.ldr`)** 3D CAD file inside `ldraw_exports/<model>.ldr`—ready to open directly in **BrickLink Studio**, LeoCAD, or LDView with zero extra dependencies.

### Key Capabilities
- **Official Part & Grid Alignment:** Maps every brick in the assembly to its real-world LEGO part ID and calibrates corner brick origins and rotations so every stud snaps flush with zero overlap or collision warnings.
- **Automatic Layer Step Grouping:** Splits the exported file by vertical layer (`Z`), so BrickLink Studio automatically recognizes the bottom-to-top build sequence.

### What You Can Do in BrickLink Studio
1. **Inspect in Interactive 3D:** Open `ldraw_exports/<model>.ldr` in [BrickLink Studio](https://www.bricklink.com/v3/studio/download.page) to rotate, zoom, and verify stud connections and collision-free fit in 3D.
2. **Recolor the Entire Build:** Replace the generator's diagnostic size-based colors with any real LEGO palette—paint sections with the Paint tool, swap matching colors via **Select → By Color**, or press `Ctrl + A` to turn the model into a single display color (such as Light Bluish Gray or White).
3. **Generate 3D Instructions & Renders:** Use Studio's **Instruction Maker** to lay out custom printable manuals from the exported layer steps, create photorealistic renders, or check real-world BrickLink part pricing and availability.

| Interactive 3D CAD View & Recoloring | Auto-Generated 3D Step Instructions |
| :---: | :---: |
| ![BrickLink Studio 3D Model View](docs/images/brick_link.png) | ![BrickLink Studio Instruction Maker](docs/images/instructions_bricklink.png) |
---

## Project Structure

### Active Core Files & Folders
| Path | Description |
| :--- | :--- |
| **`stl_lego_generatorV2.py`** | **Main working engine.** Callable `generate_lego_model()` pipeline covering voxelization, multi-pass brick packing, seam bridging, symmetry enforcement, 3-stage floating repair, BFS stability analysis, shape fidelity metrics, 3D cutaway plotting, and PDF export. |
| **`instruction_service.py`** | Standalone PDF export service called by `V2`. Generates a multi-page blueprint manual with a cover page, full BOM, per-step parts sidebar, stability alerts, and grayed-out ghost layers (`z - 1`). |
| **`stl_files/`** | Input directory storing the `.stl` 3D models used by the generator. |
| **`instruction_pdf/`** | Output directory where generated `<model>_instructions.pdf` build manuals are saved. |
| **`ldraw_service.py`** | Standalone CAD export service called by `V2`. Exports the brick assembly as a collision-free LDraw (`.ldr`) file with layer-by-layer build steps for BrickLink Studio. |
| **`ldraw_exports/`** | Output directory where generated `<model>.ldr` CAD files are saved. |
| **`requirements.txt`** | Exact Python library versions needed to recreate the virtual environment. |
| **`color_service.py`** | Optional AI coloring service called by `V2` (off by default). Uses free-tier Gemini Vision models to assign basic vertical LEGO color zones with automatic offline fallback. |
| **`benchmark.py`** | Automated multi-model and parameter trade-off benchmark runner outputting Markdown tables and `csv_output/benchmark_results.csv`. |
| **`csv_output/`** | Generated benchmark metrics directory for trade-off tables and report charts. |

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

---

*Disclaimer: LEGO® and BrickLink® are trademarks of the LEGO Group of Companies, and Google and Gemini are trademarks of Google LLC. None of these entities sponsor, authorize, or endorse this project.*
