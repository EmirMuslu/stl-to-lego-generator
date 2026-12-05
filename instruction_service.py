import os
import time
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon, Circle, Rectangle


def generate_instruction_pdf(
    instruction_bricks,
    grid_dims,
    brick_catalog,
    bom_counts,
    model_name,
    output_path=None,
    show_studs=True,
):
    """
    Exports a multi-page 2D LEGO instruction booklet as a PDF.
    Each floor draws current bricks in color over a grayed-out ghost of floor z - 1.
    """
    t0 = time.perf_counter()
    nx, ny, nz = grid_dims

    if output_path is None:
        base = os.path.splitext(os.path.basename(model_name))[0]
        output_path = os.path.join("instruction_pdf", f"{base}_instructions.pdf")

    # Lookup map for catalog display order and base swatch colors
    catalog_order = [name for name, _, _, _ in brick_catalog]
    catalog_colors = {name: color for name, _, _, color in brick_catalog}

    # Group bricks by Z-layer
    layers = defaultdict(list)
    for b in instruction_bricks:
        layers[b["z"]].append(b)

    total_bricks = len(instruction_bricks)
    active_layers = [z for z in range(nz) if layers[z]]

    with PdfPages(output_path) as pdf:
        # ---------------- PAGE 1: COVER & FULL BILL OF MATERIALS ----------------
        fig = plt.figure(figsize=(11, 8.5))
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)

        ax.text(0.5, 9.2, "LEGO BUILD INSTRUCTIONS", fontsize=22, fontweight="bold", color="#1d3557")
        ax.text(0.5, 8.65, f"Model: {model_name}", fontsize=13, color="#333333")
        ax.text(
            0.5, 8.2,
            f"Dimensions: {nx} x {ny} x {nz} studs   |   Total Bricks: {total_bricks}   |   Steps: {len(active_layers)}",
            fontsize=11, color="#555555",
        )
        ax.plot([0.5, 9.5], [7.9, 7.9], color="#cccccc", linewidth=1.2)

        ax.text(0.5, 7.4, "Complete Bill of Materials", fontsize=14, fontweight="bold", color="#1d3557")
        y_pos = 6.8
        for name in catalog_order:
            count = bom_counts.get(name, 0)
            pct = (100.0 * count / total_bricks) if total_bricks else 0.0
            ax.add_patch(Rectangle((0.6, y_pos - 0.12), 0.45, 0.30, facecolor=catalog_colors[name], edgecolor="black"))
            ax.text(1.25, y_pos, f"{name}", fontsize=11, fontweight="bold", va="center")
            ax.text(2.4, y_pos, f"{count:4d} pcs  ({pct:4.1f}%)", fontsize=11, va="center", family="monospace")
            y_pos -= 0.52

        # Stability Color Key on the right side of cover
        ax.text(5.5, 7.4, "Blueprint Color Key", fontsize=14, fontweight="bold", color="#1d3557")
        key_items = [
            ("#e2e2e2", "Previous Layer (Ghost Reference)"),
            ("#ffe600", "Overhang Warning [O] (<50% bottom support)"),
            ("#00e5ff", "Hanging Brick [H] (Clutch power from z + 1)"),
            ("#ff00ff", "Floating Island [F] (Disconnected from ground)"),
        ]
        ky = 6.8
        for col, label in key_items:
            ax.add_patch(Rectangle((5.6, ky - 0.12), 0.45, 0.30, facecolor=col, edgecolor="black"))
            ax.text(6.25, ky, label, fontsize=10.5, va="center")
            ky -= 0.55

        ax.text(
            0.5, 0.6,
            "Build Tip: Match each colored brick against the grayed-out outline of the floor below. "
            "Alert-colored bricks are labeled with their brick type directly on the grid.",
            fontsize=10, style="italic", color="#666666",
        )

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ---------------- PAGES 2..N: LAYER-BY-LAYER BLUEPRINTS ----------------
        for step_num, z in enumerate(active_layers, start=1):
            curr_bricks = layers[z]
            prev_bricks = layers[z - 1] if z > 0 else []

            fig, (ax_grid, ax_side) = plt.subplots(
                1, 2, figsize=(11, 8.5), gridspec_kw={"width_ratios": [3.3, 1.1]}
            )

            # 1. Draw Ghost Layer (z - 1) in soft gray
            for b in prev_bricks:
                pts = [(b["x"] + vx, b["y"] + vy) for vx, vy in b["verts"]]
                ax_grid.add_patch(
                    Polygon(
                        pts,
                        closed=True,
                        facecolor="#e4e4e4",
                        edgecolor="#b8b8b8",
                        linewidth=0.7,
                        linestyle="--",
                        zorder=1,
                    )
                )

            # 2. Draw Current Layer (z) in full color + optional stud circles
            layer_counts = defaultdict(int)
            layer_warnings = defaultdict(int)
            layer_warning_types = defaultdict(lambda: defaultdict(int))

            for b in curr_bricks:
                bx, by = b["x"], b["y"]
                pts = [(bx + vx, by + vy) for vx, vy in b["verts"]]
                ax_grid.add_patch(
                    Polygon(
                        pts,
                        closed=True,
                        facecolor=b["color"],
                        edgecolor="#111111",
                        linewidth=1.15,
                        zorder=3,
                    )
                )

                if show_studs:
                    for ox, oy in b["cells"]:
                        ax_grid.add_patch(
                            Circle(
                                (bx + ox + 0.5, by + oy + 0.5),
                                radius=0.22,
                                facecolor="none",
                                edgecolor="#000000",
                                alpha=0.30,
                                linewidth=0.6,
                                zorder=4,
                            )
                        )

                layer_counts[b["name"]] += 1
                if b["status"] != "stable":
                    layer_warnings[b["status"]] += 1
                    layer_warning_types[b["status"]][b["name"]] += 1

                    # Map status to a clear single-letter badge so alerts stay readable even when AI-colored
                    status_badges = {
                        "overhang": "O",
                        "hanging":  "H",
                        "floating": "F",
                    }
                    badge = status_badges.get(b["status"], "?")
                    label_text = f"{b['name']} ({badge})"

                    # Label special-colored bricks directly on the blueprint
                    cx = sum(bx + ox + 0.5 for ox, _ in b["cells"]) / len(b["cells"])
                    cy = sum(by + oy + 0.5 for _, oy in b["cells"]) / len(b["cells"])
                    ax_grid.text(
                        cx, cy, label_text,
                        ha="center", va="center",
                        fontsize=6.0, fontweight="bold", color="#111111",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78),
                        zorder=5,
                    )

            # Configure 2D blueprint grid & rulers
            ax_grid.set_xlim(0, nx)
            ax_grid.set_ylim(0, ny)
            ax_grid.set_aspect("equal", adjustable="box")

            ax_grid.set_xticks(range(0, nx + 1, 5))
            ax_grid.set_yticks(range(0, ny + 1, 5))
            ax_grid.set_xticks(range(0, nx + 1, 1), minor=True)
            ax_grid.set_yticks(range(0, ny + 1, 1), minor=True)
            ax_grid.grid(which="minor", color="#f0f0f0", linewidth=0.4, zorder=0)
            ax_grid.grid(which="major", color="#d0d0d0", linewidth=0.7, zorder=0)
            ax_grid.set_xlabel("X (studs)", fontsize=9)
            ax_grid.set_ylabel("Y (studs)", fontsize=9)
            ax_grid.set_title(
                f"Step {step_num} / {len(active_layers)}  —  Layer Z = {z + 1}  ({len(curr_bricks)} bricks)",
                fontsize=13,
                fontweight="bold",
                pad=10,
            )

            # 3. Right Sidebar: Mini Parts List for this Step
            ax_side.axis("off")
            ax_side.set_xlim(0, 1)
            ax_side.set_ylim(0, 1)

            ax_side.add_patch(
                Rectangle((0.02, 0.05), 0.96, 0.90, facecolor="#f8f9fa", edgecolor="#cccccc", linewidth=1.0)
            )
            ax_side.text(0.5, 0.90, "Parts This Step", ha="center", fontsize=11, fontweight="bold", color="#1d3557")

            sy = 0.83
            for name in catalog_order:
                cnt = layer_counts.get(name, 0)
                if cnt == 0:
                    continue
                ax_side.add_patch(
                    Rectangle((0.10, sy - 0.014), 0.18, 0.034, facecolor=catalog_colors[name], edgecolor="black")
                )
                ax_side.text(0.35, sy + 0.003, f"{name}", fontsize=10, fontweight="bold", va="center")
                ax_side.text(0.88, sy + 0.003, f"x{cnt}", fontsize=10, ha="right", va="center", family="monospace")
                sy -= 0.056

            # Show stability alerts + exact brick type breakdown on this floor
            if layer_warnings:
                sy -= 0.025
                ax_side.plot([0.10, 0.90], [sy + 0.015, sy + 0.015], color="#cccccc", linewidth=0.8)
                ax_side.text(0.5, sy - 0.015, "Layer Alerts", ha="center", fontsize=10, fontweight="bold", color="#b00020")
                sy -= 0.055
                alert_styles = [
                    ("overhang", "#ffe600", "Overhang [O]"),
                    ("hanging",  "#00e5ff", "Hanging [H]"),
                    ("floating", "#ff00ff", "Floating [F]"),
                ]
                for key, col, label in alert_styles:
                    if layer_warnings[key] > 0:
                        ax_side.add_patch(Rectangle((0.10, sy - 0.012), 0.14, 0.028, facecolor=col, edgecolor="black"))
                        ax_side.text(0.30, sy + 0.002, f"{label}: {layer_warnings[key]}", fontsize=9.5, fontweight="bold", va="center")
                        sy -= 0.036

                        # Breakdown of brick types for this alert (e.g., "2x4 x1, 1x2 x2")
                        type_counts = layer_warning_types[key]
                        parts = [f"{n} x{type_counts[n]}" for n in catalog_order if type_counts[n] > 0]
                        # Wrap 2 items per line so long lists stay inside the sidebar
                        for i in range(0, len(parts), 2):
                            line = ", ".join(parts[i:i + 2])
                            ax_side.text(0.14, sy + 0.004, line, fontsize=8.5, color="#333333", family="monospace", va="center")
                            sy -= 0.032
                        sy -= 0.012

            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"\n[Instruction Service] Saved {len(active_layers) + 1}-page manual to '{output_path}' ({elapsed_ms:.1f} ms)")
    return output_path