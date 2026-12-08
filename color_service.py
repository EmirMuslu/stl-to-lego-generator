import base64
import io
import json
import os
import urllib.error
import urllib.request

from matplotlib.figure import Figure
import numpy as np

# Curated official LDraw / BrickLink color palette
LDRAW_PALETTE = {
    0:   {"name": "Black",               "hex": "#1b2a34"},
    1:   {"name": "Blue",                "hex": "#1e5aa8"},
    2:   {"name": "Green",               "hex": "#00852b"},
    4:   {"name": "Red",                 "hex": "#b40000"},
    14:  {"name": "Yellow",              "hex": "#f2cd37"},
    15:  {"name": "White",               "hex": "#f4f4f4"},
    19:  {"name": "Tan",                 "hex": "#dec69c"},
    25:  {"name": "Orange",              "hex": "#fe8a18"},
    28:  {"name": "Dark Tan",            "hex": "#958a73"},
    70:  {"name": "Reddish Brown",       "hex": "#582a12"},
    71:  {"name": "Light Bluish Gray",   "hex": "#a0a5a9"},
    72:  {"name": "Dark Bluish Gray",    "hex": "#6c6e68"},
    84:  {"name": "Medium Dark Flesh",   "hex": "#cc702a"},
    191: {"name": "Bright Light Orange", "hex": "#f8bb3d"},
    272: {"name": "Dark Blue",           "hex": "#143044"},
    288: {"name": "Dark Green",          "hex": "#184632"},
    320: {"name": "Dark Red",            "hex": "#720e0f"},
}

# Default active model (fast, highest free-tier quota)
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Other available multimodal models (kept for reference / future GUI selector)
AVAILABLE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]


def _load_api_key() -> str | None:
    """Reads GEMINI_API_KEY from OS env or a local .env file (never committed)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _render_voxel_snapshot(voxels: np.ndarray) -> bytes:
    """Renders a fast 2-angle (front + back) PNG preview of the voxel grid in memory."""
    fig = Figure(figsize=(8, 4), dpi=110)
    angles = [(25, -45, "Front-Right View"), (25, 135, "Back-Left View")]

    for idx, (elev, azim, title) in enumerate(angles, start=1):
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        ax.voxels(voxels, facecolors="#9EA4A8", edgecolor="#4A4E52", linewidth=0.2)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(voxels.shape)
        ax.set_axis_off()
        ax.set_title(title, fontsize=9)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return buf.getvalue()


def _query_gemini_palette(
    image_bytes: bytes,
    model_name: str,
    api_key: str,
    custom_prompt: str = "",
    models: list[str] | None = None,
) -> tuple[dict, str]:
    palette_desc = ", ".join(f"{cid}: {info['name']}" for cid, info in LDRAW_PALETTE.items())
    words = custom_prompt.strip().split()[:50]
    custom_note = f" User styling instruction (follow closely): '{' '.join(words)}'." if words else ""

    prompt = (
        f"You are a LEGO Master Builder coloring a 3D voxelized sculpture converted from '{model_name}'. "
        "Look at the two 3D views and filename hint, identify what real-world object or character this is, "
        f"and assign realistic LEGO colors divided by vertical height bands (z_min_pct to z_max_pct from 0.0 bottom to 1.0 top).{custom_note} "
        f"You MUST ONLY pick ldraw_id values from this exact palette: [{palette_desc}]. "
        'Return ONLY valid JSON matching: '
        '{"subject": "short object name", "default_ldraw_id": 71, '
        '"zones": [{"z_min_pct": 0.0, "z_max_pct": 0.25, "ldraw_id": 72, "label": "base"}, ...]}'
    )

    payload = json.dumps({
        "contents": [{
            "parts": [
                {"text": prompt},
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                },
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json"},
    }).encode("utf-8")

    target_models = models if models is not None else [DEFAULT_MODEL]
    errors = []
    for model in target_models:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                text = body["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text), model
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8", errors="ignore")
            errors.append(f"{model} ({e.code}): {err_msg}")
            if e.code not in (404, 429, 503):
                break
        except Exception as e:
            errors.append(f"{model}: {e}")

    raise RuntimeError(f"Gemini color analysis failed: {' | '.join(errors)}")


def apply_ai_colors(
    bricks: list[dict],
    voxels: np.ndarray,
    stl_filename: str,
    custom_prompt: str = "",
    model: str | None = None,
) -> dict | None:
    """
    Mutates each brick dict in-place with 'ldraw_color' and 'color_hex' using Gemini Vision.
    Returns the AI color plan summary dict, or None if skipped/unavailable.
    """
    api_key = _load_api_key()
    if not api_key:
        print("[Color AI] GEMINI_API_KEY not found in environment or .env — keeping default colors.")
        return None

    try:
        active_models = [model] if model else [DEFAULT_MODEL]
        print(f"[Color AI] Analyzing '{stl_filename}' with {active_models[0]}...")
        snapshot = _render_voxel_snapshot(voxels)
        plan, used_model = _query_gemini_palette(
            snapshot,
            stl_filename,
            api_key,
            custom_prompt=custom_prompt,
            models=active_models,
        )

        max_z = max((b["z"] for b in bricks), default=1) or 1
        default_id = int(plan.get("default_ldraw_id", 71))
        if default_id not in LDRAW_PALETTE:
            default_id = 71

        zones = plan.get("zones", [])
        for b in bricks:
            z_pct = b["z"] / max_z
            chosen_id = default_id
            for zone in zones:
                if float(zone.get("z_min_pct", 0.0)) <= z_pct <= float(zone.get("z_max_pct", 1.0)) + 1e-6:
                    cid = int(zone.get("ldraw_id", default_id))
                    if cid in LDRAW_PALETTE:
                        chosen_id = cid
                    break
            b["ldraw_color"] = chosen_id
            b["color_hex"] = LDRAW_PALETTE[chosen_id]["hex"]

        subject = plan.get("subject", "Unknown")
        print(f"[Color AI] Detected '{subject}' via {used_model} — applied {len(zones)} color zone(s) to {len(bricks)} bricks.")
        plan["model_used"] = used_model
        return plan
    except Exception as exc:
        safe_err = str(exc).replace(api_key, "***")
        print(f"[Color AI] Fallback to default colors ({safe_err})")
        return None