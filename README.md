# STL to LEGO Generator

A Python tool that converts 3D `.stl` mesh files into buildable LEGO-style brick assemblies—complete with greedy brick optimization, BFS structural stability analysis, 3D cutaway visualization, and automated layer-by-layer PDF build instructions.

> **Current Working Version:** Always run **`stl_lego_generatorV2.py`**. The other `.py` scripts in the root directory are earlier development prototypes or experimental variants kept for reference and report benchmarks.

---

## Quick Start (How to Download & Run)

### 1. Clone the repository
```bash
git clone [https://github.com/vanillla-frog/stl-to-lego-generator.git](https://github.com/vanillla-frog/stl-to-lego-generator.git)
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

This will print the Engineering Report & Bill of Materials in the terminal, export a multi-page PDF manual into `instruction_pdf/`, and open an interactive 3D full view + interior cutaway window.

---

## Changing the Model & Settings

Open **`stl_lego_generatorV2.py`** and edit the `# USER SETTINGS` block at the top:

```python
MODELS_DIR = "stl_files"      # Folder containing input .stl files
STL_FILE = "cup_p.stl"        # Filename of the .stl model to convert
TARGET_SIZE = 24              # Longest dimension in LEGO studs (12–24 = fast, 48–64 = detailed)
ROTATE_X_90 = False           # Set True if a model loads lying flat on its back
EXPORT_INSTRUCTIONS = True    # Set True to generate a PDF manual in instruction_pdf/
```

Drop any new `.stl` file into the `stl_files/` folder and update `STL_FILE` to test it.

---

## Project Structure

### Active Core Files & Folders
| Path | Description |
| :--- | :--- |
| **`stl_lego_generatorV2.py`** | **Main working version.** Handles STL loading, 5:6 LEGO aspect-ratio voxelization, two-pass anti-orphan greedy brick packing (9-brick catalog including `2x2L` corners), BFS structural connectivity analysis, 3D cutaway plotting, and PDF export. |
| **`instruction_service.py`** | Standalone PDF export service called by `V2`. Generates a multi-page blueprint manual with a cover page, full BOM, per-step parts sidebar, stability alerts, and grayed-out ghost layers (`z - 1`). |
| **`stl_files/`** | Input directory storing the `.stl` 3D models used by the generator. |
| **`instruction_pdf/`** | Output directory where generated `<model>_instructions.pdf` build manuals are saved. |
| **`requirements.txt`** | Exact Python library versions needed to recreate the virtual environment. |

### Experiments & Early Prototypes
| Path | Description |
| :--- | :--- |
| `stl_lego_hollow.py` | Experimental hollow-shell variant using 3D binary erosion to carve out interior cores (kept for solid-vs-hollow structural comparison). |
| `stl_lego_generator.py` | Earlier V1 generator before the anti-orphan pass, `2x2L` corners, and PDF instruction service. |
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
