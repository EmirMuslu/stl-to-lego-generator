import csv
import os
from stl_lego_generatorV2 import MODELS_DIR, generate_lego_model

# Optional placeholder list of .stl filenames inside stl_files/.
BENCHMARK_MODELS = [
    "horse_rig.stl",
    "anubis-bust.stl",
    "cup_p.stl",
    "Trophy_2.stl",
    "helmet_m.stl",
]

# Reference models for single-model experiments. Replace None with model names like "model_1.stl"
# - PRIMARY_MODEL: used for resolution scaling & rule impact comparison
# - HOLLOW_TEST_MODEL: used for solid-vs-hollow shell comparison (ideally a thicker/volumetric mesh)
PRIMARY_MODEL = "horse_rig.stl"
HOLLOW_TEST_MODEL = "anubis-bust.stl"
RESOLUTION_STEPS = [16, 24, 36]
OUTPUT_DIR = "csv_output"


def get_available_models() -> list[str]:
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODELS_DIR)
    found = [m for m in BENCHMARK_MODELS if os.path.isfile(os.path.join(base_dir, m))]
    if not found and os.path.isdir(base_dir):
        found = sorted(f for f in os.listdir(base_dir) if f.lower().endswith(".stl"))
    return found


def run_case(experiment: str, config: str, stl_file: str, **overrides) -> dict:
    params = dict(
        stl_file=stl_file,
        target_size=24,
        export_instructions=False,
        export_ldraw=False,
        stagger_seams=True,
        enforce_symmetry=True,
        fix_floating_bricks=True,
        hollow_interior=False,
        wall_thickness=2,
        show_3d=False,
        verbose=False,
        ai_auto_color=False,
    )
    params.update(overrides)
    res = generate_lego_model(**params)
    fid = res["fidelity"]
    nx, ny, nz = res["grid_dims"]
    return {
        "experiment": experiment,
        "config": config,
        "model": res["model_name"],
        "watertight": "Yes" if res["watertight"] else "No",
        "target_size": params["target_size"],
        "grid": f"{nx}x{ny}x{nz}",
        "raw_voxels": res["raw_voxels"],
        "bricks": res["total_bricks"],
        "reduction_pct": round(res["reduction_pct"], 1),
        "fidelity_pct": round(fid["fidelity_pct"], 2),
        "mean_err": round(fid["mean_err"], 3),
        "hd95": round(fid["p95_err"], 3),
        "grounded_pct": round(res["grounded_pct"], 1),
        "islands": res["disconnected_islands"],
        "interlock_pct": round(res["interlock_rate"], 1),
        "stable_pct": round(res["stable_pct"], 1),
        "pivots": res["single_stud_pivots"],
        "time_ms": round(res["elapsed_ms"], 1),
    }


def print_markdown_table(title: str, rows: list[dict], columns: list[tuple[str, str]]):
    print(f"\n### {title}\n")
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "| " + " | ".join(":---" if idx == 0 else "---:" for idx in range(len(columns))) + " |"
    print(header)
    print(sep)
    for row in rows:
        print("| " + " | ".join(str(row[key]) for key, _ in columns) + " |")


def main():
    models = get_available_models()
    if not models:
        print(f"No .stl files found in '{MODELS_DIR}/'.")
        return

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    ref_model = PRIMARY_MODEL if PRIMARY_MODEL in models else models[0]
    hollow_model = HOLLOW_TEST_MODEL if HOLLOW_TEST_MODEL in models else ref_model
    all_rows = []

    # 1. Cross-Model Validation (Fixed Target Size = 24)
    exp1 = [run_case("Cross-Model", "Default (Size=24)", m, target_size=24) for m in models]
    all_rows.extend(exp1)
    print_markdown_table(
        "Experiment 1: Multi-Model Validation (TARGET_SIZE = 24, All Rules ON)",
        exp1,
        [
            ("model", "Model"),
            ("watertight", "Watertight"),
            ("grid", "Grid (X×Y×Z)"),
            ("bricks", "Bricks"),
            ("reduction_pct", "Reduction (%)"),
            ("fidelity_pct", "Fidelity (%)"),
            ("mean_err", "Mean Err"),
            ("hd95", "HD95"),
            ("grounded_pct", "Grounded (%)"),
            ("interlock_pct", "Interlock (%)"),
            ("time_ms", "Time (ms)"),
        ],
    )

    # 2. Resolution Scaling Trade-Off (16 vs 24 vs 36)
    exp2 = [run_case("Resolution Scaling", f"Size={sz}", ref_model, target_size=sz) for sz in RESOLUTION_STEPS]
    all_rows.extend(exp2)
    print_markdown_table(
        f"Experiment 2: Resolution Scaling Trade-Off ({ref_model})",
        exp2,
        [
            ("target_size", "Target Size"),
            ("grid", "Grid (X×Y×Z)"),
            ("raw_voxels", "Voxels"),
            ("bricks", "Bricks"),
            ("fidelity_pct", "Fidelity (%)"),
            ("mean_err", "Mean Err (studs)"),
            ("hd95", "HD95 (studs)"),
            ("time_ms", "Time (ms)"),
        ],
    )

    # 3. Structural Rules Ablation (on complex overhanging model)
    ablation_configs = [
        ("Naive Greedy (Rules OFF)", dict(stagger_seams=False, enforce_symmetry=False, fix_floating_bricks=False, hollow_interior=False)),
        ("Full Structural (Rules ON)", dict(stagger_seams=True, enforce_symmetry=True, fix_floating_bricks=True, hollow_interior=False)),
    ]
    exp3 = [run_case("Rule Ablation", cfg_name, ref_model, target_size=24, **cfg) for cfg_name, cfg in ablation_configs]
    all_rows.extend(exp3)
    print_markdown_table(
        f"Experiment 3: Structural Rule Ablation ({ref_model}, Size = 24)",
        exp3,
        [
            ("config", "Configuration"),
            ("bricks", "Bricks"),
            ("grounded_pct", "Grounded (%)"),
            ("islands", "Islands"),
            ("interlock_pct", "Interlock (%)"),
            ("stable_pct", "Stable (%)"),
            ("pivots", "1-Stud Pivots"),
            ("time_ms", "Time (ms)"),
        ],
    )

    # 4. Solid vs. Hollow Shell Comparison (on dense volumetric model)
    hollow_configs = [
        ("Solid Core",              dict(hollow_interior=False)),
        ("Hollow Shell (Wall = 2)", dict(hollow_interior=True, wall_thickness=2)),
        ("Hollow Shell (Wall = 1)", dict(hollow_interior=True, wall_thickness=1)),
    ]
    exp4 = [run_case("Hollow Shell", cfg_name, hollow_model, target_size=24, **cfg) for cfg_name, cfg in hollow_configs]
    all_rows.extend(exp4)
    print_markdown_table(
        f"Experiment 4: Solid vs. Hollow Interior Trade-Off ({hollow_model}, Size = 24)",
        exp4,
        [
            ("config", "Configuration"),
            ("raw_voxels", "Shell Voxels"),
            ("bricks", "Bricks"),
            ("reduction_pct", "Reduction vs Solid (%)"),
            ("fidelity_pct", "Fidelity (%)"),
            ("stable_pct", "Stable (%)"),
            ("time_ms", "Time (ms)"),
        ],
    )

    # Save single unified CSV inside csv_output/
    csv_path = os.path.join(out_dir, "benchmark_results.csv")
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n[Benchmark] Saved {len(all_rows)} runs to '{csv_path}'.")


if __name__ == "__main__":
    main()