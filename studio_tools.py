"""Studio utility engines for ComfyUI-MLX-Vision:
- Local Apple Silicon MLX VLM analysis (Qwen3-VL / Qwen2.5-VL via mlx-vlm)
- Bitmap-to-Vector .svg conversion (vtracer)
- 2D Modular Auto-Tile / Wang & 47-Tile Blob Tileset builder (Godot / Unity / Tiled)
- Multi-Shot Trailer & Commercial Video Assembler (cuts, crossfades, dips, wipes)
"""

from __future__ import annotations

import gc
import json
import math
import os
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

import folder_paths
import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

VLM_MODELS: dict[str, str] = {
    "Qwen3-VL 8B Instruct (4-bit MLX — Recommended)": "mlx-community/Qwen3-VL-8B-Instruct-4bit",
    "Qwen3-VL 4B Instruct (8-bit MLX — Fast)": "mlx-community/Qwen3-VL-4B-Instruct-8bit",
    "Qwen3-VL 8B Instruct (8-bit MLX — High Precision)": "mlx-community/Qwen3-VL-8B-Instruct-8bit",
    "Qwen2.5-VL 7B Instruct (4-bit MLX)": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
}

VLM_PRESETS: dict[str, str] = {
    "Video Prompt (LTX-2.3 / Cinematic Motion)": (
        "Write a single vivid, cinematic text-to-video prompt describing this scene for LTX-2.3. "
        "Include subject action, camera movement, lens/lighting, atmosphere, and natural motion details. "
        "Output ONLY the prompt paragraph with no preamble or quotes."
    ),
    "SFX & Foley Prompt (MOSS-SFX / HunyuanFoley)": (
        "Write a concise sound-design and foley description for what should be heard in this scene "
        "(materials, footsteps, ambient environment, room acoustics, mic perspective, zero music). "
        "Output ONLY the sound prompt."
    ),
    "Image Edit / Style Prompt (Qwen-Image 2.1)": (
        "Describe this image's subject, composition, wardrobe/materials, lighting, color palette, and art style "
        "as a crisp image-generation prompt. Output ONLY the prompt."
    ),
    "Game Asset Metadata JSON (Name, Category, Biome, Tags)": (
        "Analyze this game asset/scene and output ONLY valid JSON with keys: "
        '{"name": str, "category": str, "biome": str, "art_style": str, "materials": [str], "tags": [str], "short_description": str}.'
    ),
    "LoRA Training Caption (Clean Detailed)": (
        "Write a clean, objective, comma-separated training caption describing subject appearance, pose, "
        "clothing/materials, background, lighting, and framing. Avoid subjective praise words. Output ONLY the caption."
    ),
    "Custom Prompt": "",
}


def run_vlm_analyze_mlx(
    images: torch.Tensor,
    model_choice: str,
    preset: str,
    custom_prompt: str,
    max_tokens: int,
    temperature: float,
    max_frames: int,
    custom_model: str,
    cache: dict[Any, Any],
    unload_after: bool,
) -> str:
    """Run local Apple Silicon MLX VLM inference on a single image or sampled video frames."""
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    repo_id = (custom_model or "").strip() or VLM_MODELS[model_choice]
    cache_key = ("mlx_vlm", repo_id)

    if cache_key not in cache:
        cache.clear()
        gc.collect()
        mx.clear_cache()
        model, processor = load(repo_id)
        cache[cache_key] = (model, processor)

    model, processor = cache[cache_key]
    prompt_text = custom_prompt.strip() if preset == "Custom Prompt" else VLM_PRESETS[preset]
    if custom_prompt.strip() and preset != "Custom Prompt":
        prompt_text = f"{prompt_text}\n\nAdditional guidance: {custom_prompt.strip()}"
    if not prompt_text:
        prompt_text = "Describe this image in clear, concise detail."

    n = int(images.shape[0])
    k = max(1, min(n, int(max_frames)))
    idxs = np.linspace(0, n - 1, k, dtype=np.int64) if n > k else np.arange(n, dtype=np.int64)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_paths: list[str] = []
            for rank, fi in enumerate(idxs):
                arr = (images[int(fi), :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
                pil_img = Image.fromarray(arr, mode="RGB")
                # Cap longest side at 1024px so VLM stays snappy & low-memory on 4K stills
                if max(pil_img.size) > 1024:
                    pil_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                p = os.path.join(tmpdir, f"frame_{rank:02d}.png")
                pil_img.save(p, format="PNG")
                img_paths.append(p)

            formatted = apply_chat_template(
                processor,
                model.config,
                prompt_text,
                num_images=len(img_paths),
            )
            result = generate(
                model,
                processor,
                formatted,
                image=img_paths,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                verbose=False,
            )
            text = result.text if hasattr(result, "text") else str(result)
            return text.strip()
    finally:
        if unload_after:
            cache.clear()
            gc.collect()
            mx.clear_cache()
        else:
            mx.clear_cache()


def convert_image_to_svg(
    image: torch.Tensor,
    color_mode: str,
    preset: str,
    filter_speckle: int,
    color_precision: int,
    max_colors: int,
    save_svg: bool,
    filename_prefix: str,
) -> tuple[str, str]:
    """Convert a ComfyUI IMAGE tensor to a crisp scalable vector .svg via vtracer."""
    import vtracer

    arr = (image[0, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    h, w = arr.shape[:2]
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    if preset == "Simple Flat Icon":
        corner_th, layer_diff, splice_th = 60, 24, 45
    elif preset == "Detailed Illustration":
        corner_th, layer_diff, splice_th = 45, 10, 35
    else:  # Logo / Crisp Vector
        corner_th, layer_diff, splice_th = 55, 16, 45

    cfg = vtracer.Config(
        clustering="binary" if "Binary" in color_mode else "color-cluster",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=int(filter_speckle),
        color_precision=int(color_precision),
        layer_difference=layer_diff,
        corner_threshold=corner_th,
        splice_threshold=splice_th,
        max_colors=int(max_colors) if int(max_colors) > 0 else None,
    )
    svg_code = vtracer.convert_bytes(png_bytes, config=cfg, format="png")

    saved_path = ""
    if save_svg:
        out_dir = folder_paths.get_output_directory()
        full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, w, h)
        os.makedirs(full_folder, exist_ok=True)
        saved_path = os.path.join(full_folder, f"{base}_{counter:05d}.svg")
        with open(saved_path, "w", encoding="utf-8") as f:
            f.write(svg_code)
    return svg_code, saved_path


# Standard 47 valid 8-neighbor Blob bitmasks (N=1, NE=2, E=4, SE=8, S=16, SW=32, W=64, NW=128)
_BLOB_47_MASKS = [
    0, 1, 4, 5, 7, 16, 17, 20, 21, 23, 28, 29, 31, 64, 65, 68,
    69, 71, 80, 81, 84, 85, 87, 92, 93, 95, 112, 113, 116, 117, 119, 124,
    125, 127, 193, 197, 199, 209, 213, 215, 221, 223, 241, 245, 247, 253, 255,
]


def _make_tile_mask(size: int, bitmask: int, border_frac: float, softness: float, is_47: bool) -> np.ndarray:
    """Build a smooth [0, 1] SDF mask (1 = fill terrain, 0 = outer border) matching cardinal & corner neighbors."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(u, v)  # yy=0 top (N), yy=1 bottom (S), xx=0 left (W), xx=1 right (E)

    b = float(border_frac)
    if is_47:
        has_n = bool(bitmask & 1)
        has_ne = bool(bitmask & 2)
        has_e = bool(bitmask & 4)
        has_se = bool(bitmask & 8)
        has_s = bool(bitmask & 16)
        has_sw = bool(bitmask & 32)
        has_w = bool(bitmask & 64)
        has_nw = bool(bitmask & 128)
    else:
        # 16-tile cardinal bitmask: N=1, E=2, S=4, W=8
        has_n = bool(bitmask & 1)
        has_e = bool(bitmask & 2)
        has_s = bool(bitmask & 4)
        has_w = bool(bitmask & 8)
        has_ne = has_n and has_e
        has_se = has_s and has_e
        has_sw = has_s and has_w
        has_nw = has_n and has_w

    # Signed distance inside fill region (positive = inside fill)
    d = np.full((size, size), 1.0, dtype=np.float32)
    if not has_n:
        d = np.minimum(d, yy - b)
    if not has_s:
        d = np.minimum(d, (1.0 - yy) - b)
    if not has_w:
        d = np.minimum(d, xx - b)
    if not has_e:
        d = np.minimum(d, (1.0 - xx) - b)

    # Round outer corners smoothly when two adjacent cardinal edges are open
    for open_a, open_b, cx, cy in (
        (not has_n, not has_w, b, b),
        (not has_n, not has_e, 1.0 - b, b),
        (not has_s, not has_w, b, 1.0 - b),
        (not has_s, not has_e, 1.0 - b, 1.0 - b),
    ):
        if open_a and open_b:
            r = b * 0.55
            in_corner = (
                ((xx < cx) if cx < 0.5 else (xx > cx))
                & ((yy < cy) if cy < 0.5 else (yy > cy))
            )
            dist_c = r - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            d = np.where(in_corner, np.minimum(d, dist_c), d)

    # Inner corner notches for 47-tile Blob bitmasks (both cardinals connected, diagonal open)
    if is_47:
        for cond, cx, cy in (
            (has_n and has_e and not has_ne, 1.0, 0.0),
            (has_s and has_e and not has_se, 1.0, 1.0),
            (has_s and has_w and not has_sw, 0.0, 1.0),
            (has_n and has_w and not has_nw, 0.0, 0.0),
        ):
            if cond:
                dist_ic = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - b
                d = np.minimum(d, dist_ic)

    # Organic micro-noise along transition border for natural stone/grass edges
    angle = (xx * 6.0 + yy * 6.0) * math.pi
    ripple = 0.012 * np.sin(angle * 2.0) * np.cos((xx - yy) * 14.0)
    d = d + ripple

    s = max(0.005, float(softness) * 0.12)
    t = np.clip((d + s) / (2.0 * s), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def build_auto_tileset(
    fill_texture: torch.Tensor,
    border_texture: torch.Tensor | None,
    tile_size: int,
    layout: str,
    border_thickness: float,
    edge_softness: float,
    save_tileset_and_json: bool,
    filename_prefix: str,
) -> tuple[torch.Tensor, torch.Tensor, str, str]:
    """Generate a 16-tile (4x4) or 47-tile Blob (8x6) 2D auto-tileset PNG + Godot/Unity bitmask JSON."""
    ts = int(tile_size)
    is_47 = "47-Tile" in layout
    masks = _BLOB_47_MASKS if is_47 else list(range(16))
    cols, rows = (8, 6) if is_47 else (4, 4)

    fill_t = F.interpolate(
        fill_texture[0:1, :, :, :3].to(torch.float32).permute(0, 3, 1, 2),
        size=(ts, ts), mode="bilinear", align_corners=False,
    )[0].permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0)

    if border_texture is not None:
        bord_t = F.interpolate(
            border_texture[0:1, :, :, :3].to(torch.float32).permute(0, 3, 1, 2),
            size=(ts, ts), mode="bilinear", align_corners=False,
        )[0].permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0)
        transparent_bg = False
    else:
        bord_t = np.zeros_like(fill_t)
        transparent_bg = True

    sheet_w, sheet_h = cols * ts, rows * ts
    sheet_rgb = np.zeros((sheet_h, sheet_w, 3), dtype=np.float32)
    sheet_a = np.zeros((sheet_h, sheet_w), dtype=np.float32) if transparent_bg else np.ones((sheet_h, sheet_w), dtype=np.float32)

    tiles_meta = []
    for idx, bm in enumerate(masks):
        r, c = divmod(idx, cols)
        y0, x0 = r * ts, c * ts
        m = _make_tile_mask(ts, bm, border_thickness, edge_softness, is_47=is_47)
        if transparent_bg:
            # Darken outer 2px rim slightly for crisp 2D edge readability
            rim = np.clip((m - 0.15) / 0.35, 0.55, 1.0)[:, :, None]
            sheet_rgb[y0 : y0 + ts, x0 : x0 + ts] = fill_t * rim
            sheet_a[y0 : y0 + ts, x0 : x0 + ts] = m
        else:
            m3 = m[:, :, None]
            sheet_rgb[y0 : y0 + ts, x0 : x0 + ts] = fill_t * m3 + bord_t * (1.0 - m3)
            sheet_a[y0 : y0 + ts, x0 : x0 + ts] = 1.0

        tiles_meta.append({"index": idx, "bitmask": bm, "col": c, "row": r, "x": x0, "y": y0, "w": ts, "h": ts})

    meta = {
        "layout": "blob_47_8bit" if is_47 else "cardinal_16_4bit",
        "bit_legend": "N=1,NE=2,E=4,SE=8,S=16,SW=32,W=64,NW=128" if is_47 else "N=1,E=2,S=4,W=8",
        "tile_size": ts,
        "columns": cols,
        "rows": rows,
        "tiles": tiles_meta,
    }
    meta_json = json.dumps(meta, indent=2)

    saved_paths: list[str] = []
    if save_tileset_and_json:
        out_dir = folder_paths.get_output_directory()
        full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, sheet_w, sheet_h)
        os.makedirs(full_folder, exist_ok=True)
        tag = "blob47" if is_47 else "wang16"
        png_path = os.path.join(full_folder, f"{base}_{counter:05d}_{tag}.png")
        json_path = os.path.join(full_folder, f"{base}_{counter:05d}_{tag}.json")
        rgba_u8 = np.concatenate(
            [
                np.clip(np.round(sheet_rgb * 255.0), 0, 255).astype(np.uint8),
                np.clip(np.round(sheet_a * 255.0), 0, 255).astype(np.uint8)[:, :, None],
            ],
            axis=-1,
        )
        Image.fromarray(rgba_u8, mode="RGBA").save(png_path, format="PNG")
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(meta_json)
        saved_paths = [png_path, json_path]

    return (
        torch.from_numpy(sheet_rgb).unsqueeze(0),
        torch.from_numpy(sheet_a).unsqueeze(0),
        meta_json,
        " | ".join(saved_paths),
    )


def _resize_cover(frames: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Aspect-preserving center-crop cover resize of (N, H, W, 3) -> (N, target_h, target_w, 3)."""
    n, h, w, _ = frames.shape
    x = frames[:, :, :, :3].to(torch.float32)
    if h == target_h and w == target_w:
        return x
    scale = max(target_h / max(1, h), target_w / max(1, w))
    nh, nw = max(target_h, int(round(h * scale))), max(target_w, int(round(w * scale)))
    resized = F.interpolate(x.permute(0, 3, 1, 2), size=(nh, nw), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    y0 = (nh - target_h) // 2
    x0 = (nw - target_w) // 2
    return resized[:, y0 : y0 + target_h, x0 : x0 + target_w, :]


def assemble_multishot_sequence(
    shots: list[torch.Tensor],
    transition: str,
    transition_frames: int,
    target_width: int,
    target_height: int,
    still_hold_frames: int,
    fade_in_frames: int,
    fade_out_frames: int,
) -> tuple[torch.Tensor, int]:
    """Assemble 1..6 video/still shots into one unified sequence with cuts, crossfades, dips, or wipes."""
    first = shots[0]
    th = int(target_height) if int(target_height) > 0 else int(first.shape[1])
    tw = int(target_width) if int(target_width) > 0 else int(first.shape[2])
    # Keep even dimensions for H.264/HEVC encoding safety
    th = max(16, (th // 2) * 2)
    tw = max(16, (tw // 2) * 2)

    norm_shots: list[torch.Tensor] = []
    for s in shots:
        s_res = _resize_cover(s, th, tw)
        if s_res.shape[0] == 1 and int(still_hold_frames) > 1:
            s_res = s_res.repeat(int(still_hold_frames), 1, 1, 1)
        norm_shots.append(s_res)

    out = norm_shots[0]
    tf = int(transition_frames)

    for nxt in norm_shots[1:]:
        if transition == "Hard Cut" or tf <= 0:
            out = torch.cat([out, nxt], dim=0)
            continue

        k = min(tf, out.shape[0] - 1, nxt.shape[0] - 1)
        if k <= 0:
            out = torch.cat([out, nxt], dim=0)
            continue

        tail = out[-k:]
        head = nxt[:k]
        t = torch.linspace(0.0, 1.0, k + 2, dtype=torch.float32, device=out.device)[1:-1].view(k, 1, 1, 1)

        if transition == "Crossfade":
            mid = tail * (1.0 - t) + head * t
        elif transition in ("Dip to Black", "Dip to White"):
            dip_val = 0.0 if "Black" in transition else 1.0
            first_half = t <= 0.5
            a_w = (1.0 - 2.0 * t).clamp(0.0, 1.0)
            b_w = (2.0 * t - 1.0).clamp(0.0, 1.0)
            mid = torch.where(first_half, tail * a_w + dip_val * (1.0 - a_w), head * b_w + dip_val * (1.0 - b_w))
        elif transition == "Wipe Left":
            xs = torch.linspace(0.0, 1.0, tw, dtype=torch.float32, device=out.device).view(1, 1, tw, 1)
            mask = torch.sigmoid((xs - (1.0 - t)) * 60.0)
            mid = tail * (1.0 - mask) + head * mask
        else:
            mid = tail * (1.0 - t) + head * t

        out = torch.cat([out[:-k], mid, nxt[k:]], dim=0)

    # Optional head fade-in and tail fade-out from/to black
    if int(fade_in_frames) > 0:
        fi = min(int(fade_in_frames), out.shape[0])
        ramp = torch.linspace(0.0, 1.0, fi, dtype=torch.float32, device=out.device).view(fi, 1, 1, 1)
        out = out.clone()
        out[:fi] = out[:fi] * ramp

    if int(fade_out_frames) > 0:
        fo = min(int(fade_out_frames), out.shape[0])
        ramp = torch.linspace(1.0, 0.0, fo, dtype=torch.float32, device=out.device).view(fo, 1, 1, 1)
        out = out.clone()
        out[-fo:] = out[-fo:] * ramp

    return out.clamp(0.0, 1.0), int(out.shape[0])
