"""ComfyUI-MLX-Vision: Native Apple Silicon MLX image generation, multi-reference editing, SeedVR2 upscaling, and commercial color grading / 3D LUT finishing."""

from __future__ import annotations

import gc
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import ComfyExtension, IO
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from typing_extensions import override

from .studio_tools import (
    VLM_MODELS,
    VLM_PRESETS,
    assemble_multishot_sequence,
    build_auto_tileset,
    convert_image_to_svg,
    run_vlm_analyze_mlx,
)

_T2I_MODELS = {
    "Qwen-Image 2.1 Turbo (MLX, 8 steps)": ("qwen21", "qwen_image_21_turbo", 8, 1.0, 32),
    "Z-Image Turbo (MLX, 9 steps)": ("z_image", "z_image_turbo", 9, 0.0, 16),
    "FLUX.2 Klein 4B (MLX, 4 steps)": ("flux2", "flux2_klein_4b", 4, 1.0, 16),
    "FLUX.2 Klein 9B (MLX, 4 steps, HF login)": ("flux2", "flux2_klein_9b", 4, 1.0, 16),
    "FLUX.3 Klein (MLX, 16 steps, HF login)": ("flux3", "flux3_image_klein", 16, 1.0, 16),
    "Qwen-Image 2.1 (MLX, 40 steps)": ("qwen21", "qwen_image_21", 40, 1.0, 32),
}

_EDIT_MODELS = {
    "Qwen-Image 2.1 Turbo Edit (MLX, 8 steps, RGBA)": ("qwen21_edit", "qwen_image_21_turbo", 8, 1.0, 32),
    "FLUX.2 Klein 4B Edit (MLX, 4 steps)": ("flux2_edit", "flux2_klein_4b", 4, 1.0, 16),
    "FLUX.2 Klein 9B Edit (MLX, 4 steps, HF login)": ("flux2_edit", "flux2_klein_9b", 4, 1.0, 16),
    "FLUX.3 Klein Edit (MLX, 16 steps, HF login)": ("flux3_edit", "flux3_image_klein", 16, 1.0, 16),
    "Qwen-Image 2.1 Edit (MLX, 25 steps, RGBA)": ("qwen21_edit", "qwen_image_21", 25, 1.0, 32),
}

_UPSCALER_MODELS = {
    "SeedVR2 3B (MLX, 1-step diffusion)": ("seedvr2", "seedvr2_3b"),
    "SeedVR2 7B (MLX, 1-step diffusion)": ("seedvr2", "seedvr2_7b"),
}

_QUANT_OPTIONS = {
    "8-bit (recommended)": 8,
    "none (full precision)": None,
    "4-bit (lowest RAM)": 4,
}

_MODEL_CACHE: dict[tuple[str, str, int | None], Any] = {}


def _unload_cached_models() -> None:
    if not _MODEL_CACHE:
        return
    _MODEL_CACHE.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def _load_mflux_model(family: str, config_method: str, quantize: int | None) -> Any:
    key = (family, config_method, quantize)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    _unload_cached_models()
    from mflux.models.common.config import ModelConfig

    model_config = getattr(ModelConfig, config_method)()

    if family == "z_image":
        from mflux.models.z_image import ZImage

        model = ZImage(quantize=quantize, model_config=model_config)
    elif family == "flux2":
        from mflux.models.flux2.variants import Flux2Klein

        model = Flux2Klein(quantize=quantize, model_config=model_config)
    elif family == "flux2_edit":
        from mflux.models.flux2.variants import Flux2KleinEdit

        model = Flux2KleinEdit(quantize=quantize, model_config=model_config)
    elif family == "flux3":
        from mflux.models.flux3.variants import Flux3Klein

        model = Flux3Klein(quantize=quantize, model_config=model_config)
    elif family == "flux3_edit":
        from mflux.models.flux3.variants import Flux3KleinEdit

        model = Flux3KleinEdit(quantize=quantize, model_config=model_config)
    elif family == "qwen21":
        from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

        model = QwenImage21(quantize=quantize, model_config=model_config)
    elif family == "qwen21_edit":
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

        model = QwenImage21Edit(quantize=quantize, model_config=model_config)
    elif family == "seedvr2":
        from mflux.models.seedvr2 import SeedVR2

        model = SeedVR2(quantize=quantize, model_config=model_config)
    else:
        raise ValueError(f"Unknown mflux family: {family}")

    _MODEL_CACHE[key] = model
    return model


def _snap_dim(value: int, multiple: int) -> int:
    return max(multiple, (int(value) // multiple) * multiple)


def _comfy_image_to_pil(image: torch.Tensor) -> Image.Image:
    tensor = image[0] if image.ndim == 4 else image
    arr = np.clip(tensor.detach().cpu().to(torch.float32).numpy() * 255.0, 0, 255).astype(np.uint8)
    if arr.shape[-1] == 4:
        return Image.fromarray(arr, mode="RGBA")
    return Image.fromarray(arr[..., :3], mode="RGB")


def _comfy_mask_to_pil(mask: torch.Tensor) -> Image.Image:
    tensor = mask[0] if mask.ndim == 3 else mask
    arr = np.clip(tensor.detach().cpu().to(torch.float32).numpy() * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _write_pil_temp_png(img: Image.Image) -> str:
    fd, path = tempfile.mkstemp(prefix="comfy_mlx_vis_", suffix=".png")
    os.close(fd)
    img.save(path, format="PNG")
    return path


def _pil_to_comfy_image_and_mask(pil_img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    if pil_img.mode == "RGBA":
        rgba = np.asarray(pil_img, dtype=np.float32) / 255.0
        rgb = torch.from_numpy(np.ascontiguousarray(rgba[..., :3])).unsqueeze(0)
        alpha = torch.from_numpy(np.ascontiguousarray(rgba[..., 3])).unsqueeze(0)
        return rgb, alpha

    rgb_img = pil_img.convert("RGB")
    rgb_np = np.asarray(rgb_img, dtype=np.float32) / 255.0
    rgb = torch.from_numpy(np.ascontiguousarray(rgb_np)).unsqueeze(0)
    alpha = torch.ones((1, rgb_np.shape[0], rgb_np.shape[1]), dtype=torch.float32)
    return rgb, alpha


class MLXImageGenerate(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXImageGenerate",
            display_name="MLX Image Generate (Qwen 2.1 / Z-Image / FLUX Klein)",
            category="image/mlx",
            description="Native Apple Silicon MLX text-to-image generation via mflux.",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=list(_T2I_MODELS.keys()),
                    default="Qwen-Image 2.1 Turbo (MLX, 8 steps)",
                ),
                IO.Combo.Input(
                    "quantize",
                    options=list(_QUANT_OPTIONS.keys()),
                    default="8-bit (recommended)",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="Cinematic wide shot of a futuristic glass studio overlooking misty alpine mountains at golden hour, warm interior lighting, photorealistic, sharp focus",
                ),
                IO.String.Input(
                    "negative_prompt",
                    multiline=False,
                    default="",
                    optional=True,
                    tooltip="Optional negative prompt (used when guidance > 1.0 on models that support CFG).",
                ),
                IO.Int.Input("width", default=1024, min=256, max=2048, step=32),
                IO.Int.Input("height", default=1024, min=256, max=2048, step=32),
                IO.Int.Input(
                    "steps",
                    default=0,
                    min=0,
                    max=80,
                    tooltip="Inference steps (0 = model default: 8 for Qwen 2.1 Turbo, 9 for Z-Image Turbo, 4 for FLUX.2 Klein, 16 for FLUX.3 Klein).",
                ),
                IO.Float.Input(
                    "guidance",
                    default=0.0,
                    min=0.0,
                    max=10.0,
                    step=0.1,
                    tooltip="Guidance scale (0 = model default).",
                ),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after generation.",
                ),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        model: str,
        quantize: str,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        seed: int,
        unload_after: bool,
        negative_prompt: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        if not prompt or not prompt.strip():
            raise ValueError("MLXImageGenerate requires a non-empty prompt.")

        family, config_method, default_steps, default_guidance, dim_mult = _T2I_MODELS[model]
        q_bits = _QUANT_OPTIONS[quantize]
        w = _snap_dim(width, dim_mult)
        h = _snap_dim(height, dim_mult)
        num_steps = int(steps) if steps > 0 else default_steps
        cfg = float(guidance) if guidance > 0.0 else default_guidance
        clean_neg = (negative_prompt or "").strip() or None

        try:
            gen_model = _load_mflux_model(family, config_method, q_bits)
            if family == "z_image":
                gen_kwargs: dict[str, Any] = {
                    "seed": int(seed),
                    "prompt": prompt.strip(),
                    "num_inference_steps": num_steps,
                    "width": w,
                    "height": h,
                }
                if guidance > 0.0:
                    gen_kwargs["guidance"] = cfg
                if clean_neg:
                    gen_kwargs["negative_prompt"] = clean_neg
                result = gen_model.generate_image(**gen_kwargs)
            elif family == "flux2":
                result = gen_model.generate_image(
                    seed=int(seed),
                    prompt=prompt.strip(),
                    num_inference_steps=num_steps,
                    width=w,
                    height=h,
                    guidance=cfg,
                )
            elif family == "flux3":
                gen_kwargs = {
                    "seed": int(seed),
                    "prompt": prompt.strip(),
                    "num_inference_steps": num_steps,
                    "width": w,
                    "height": h,
                }
                if guidance > 0.0:
                    gen_kwargs["guidance"] = cfg
                result = gen_model.generate_image(**gen_kwargs)
            else:
                gen_kwargs = {
                    "seed": int(seed),
                    "prompt": prompt.strip(),
                    "num_inference_steps": num_steps,
                    "width": w,
                    "height": h,
                    "guidance": cfg,
                }
                if clean_neg:
                    gen_kwargs["negative_prompt"] = clean_neg
                result = gen_model.generate_image(**gen_kwargs)

            rgb, _ = _pil_to_comfy_image_and_mask(result.image)
        finally:
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(rgb)


class MLXImageEdit(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXImageEdit",
            display_name="MLX Image Edit (Qwen 2.1 / FLUX Klein)",
            category="image/mlx",
            description="Native Apple Silicon MLX instruction-based single/multi-reference image editing, relighting, and RGBA cutouts via mflux.",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=list(_EDIT_MODELS.keys()),
                    default="Qwen-Image 2.1 Turbo Edit (MLX, 8 steps, RGBA)",
                ),
                IO.Combo.Input(
                    "quantize",
                    options=list(_QUANT_OPTIONS.keys()),
                    default="8-bit (recommended)",
                ),
                IO.Image.Input("image_1", tooltip="Primary image to edit."),
                IO.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Optional second reference image (e.g. clothing, object, or target scene).",
                ),
                IO.Image.Input("image_3", optional=True, tooltip="Optional third reference image."),
                IO.Mask.Input("mask", optional=True, tooltip="Optional inpainting mask (Qwen-Image 2.1 Edit)."),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="Relight the scene with warm sunset golden-hour lighting from the left, preserve the subject's face, pose, and exact details",
                ),
                IO.String.Input(
                    "negative_prompt",
                    multiline=False,
                    default="",
                    optional=True,
                ),
                IO.Int.Input(
                    "width",
                    default=0,
                    min=0,
                    max=2048,
                    step=32,
                    tooltip="Output width (0 = auto match image_1 aspect / output_resolution).",
                ),
                IO.Int.Input(
                    "height",
                    default=0,
                    min=0,
                    max=2048,
                    step=32,
                    tooltip="Output height (0 = auto match image_1 aspect / output_resolution).",
                ),
                IO.Int.Input(
                    "output_resolution",
                    default=1024,
                    min=512,
                    max=2048,
                    step=64,
                    tooltip="Target resolution when width/height are 0 (Qwen-Image 2.1 Edit).",
                ),
                IO.Int.Input(
                    "steps",
                    default=0,
                    min=0,
                    max=80,
                    tooltip="Inference steps (0 = model default: 8 for Qwen 2.1 Turbo, 4 for FLUX.2 Klein, 16 for FLUX.3 Klein).",
                ),
                IO.Float.Input(
                    "guidance",
                    default=0.0,
                    min=0.0,
                    max=10.0,
                    step=0.1,
                    tooltip="Guidance scale (0 = model default).",
                ),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after generation.",
                ),
            ],
            outputs=[
                IO.Image.Output(display_name="image"),
                IO.Mask.Output(display_name="alpha_mask"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model: str,
        quantize: str,
        image_1: torch.Tensor,
        prompt: str,
        width: int,
        height: int,
        output_resolution: int,
        steps: int,
        guidance: float,
        seed: int,
        unload_after: bool,
        image_2: torch.Tensor | None = None,
        image_3: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        negative_prompt: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        if not prompt or not prompt.strip():
            raise ValueError("MLXImageEdit requires a non-empty edit instruction prompt.")

        family, config_method, default_steps, default_guidance, dim_mult = _EDIT_MODELS[model]
        q_bits = _QUANT_OPTIONS[quantize]
        num_steps = int(steps) if steps > 0 else default_steps
        cfg = float(guidance) if guidance > 0.0 else default_guidance
        clean_neg = (negative_prompt or "").strip() or None

        pil_images = [_comfy_image_to_pil(image_1)]
        if image_2 is not None:
            pil_images.append(_comfy_image_to_pil(image_2))
        if image_3 is not None:
            pil_images.append(_comfy_image_to_pil(image_3))

        src_w, src_h = pil_images[0].size
        out_w = _snap_dim(width, dim_mult) if width > 0 else _snap_dim(src_w, dim_mult)
        out_h = _snap_dim(height, dim_mult) if height > 0 else _snap_dim(src_h, dim_mult)

        temp_files: list[str] = []
        try:
            edit_model = _load_mflux_model(family, config_method, q_bits)
            if family == "qwen21_edit":
                gen_kwargs: dict[str, Any] = {
                    "seed": int(seed),
                    "prompt": prompt.strip(),
                    "num_inference_steps": num_steps,
                    "guidance": cfg,
                    "image_paths": pil_images,
                    "output_resolution": int(output_resolution),
                    "use_kv_cache": True,
                }
                if width > 0 and height > 0:
                    gen_kwargs["width"] = out_w
                    gen_kwargs["height"] = out_h
                if clean_neg:
                    gen_kwargs["negative_prompt"] = clean_neg
                if mask is not None:
                    gen_kwargs["mask_image"] = _comfy_mask_to_pil(mask)
                result = edit_model.generate_image(**gen_kwargs)
            elif family == "flux2_edit":
                for pil_img in pil_images:
                    temp_files.append(_write_pil_temp_png(pil_img))
                result = edit_model.generate_image(
                    seed=int(seed),
                    prompt=prompt.strip(),
                    num_inference_steps=num_steps,
                    width=out_w,
                    height=out_h,
                    guidance=cfg,
                    image_paths=temp_files,
                )
            else:
                for pil_img in pil_images:
                    temp_files.append(_write_pil_temp_png(pil_img))
                gen_kwargs = {
                    "seed": int(seed),
                    "prompt": prompt.strip(),
                    "image_paths": temp_files,
                    "num_inference_steps": num_steps,
                }
                if width > 0 and height > 0:
                    gen_kwargs["width"] = out_w
                    gen_kwargs["height"] = out_h
                if guidance > 0.0:
                    gen_kwargs["guidance"] = cfg
                result = edit_model.generate_image(**gen_kwargs)

            rgb, alpha = _pil_to_comfy_image_and_mask(result.image)
        finally:
            for path in temp_files:
                if os.path.exists(path):
                    os.unlink(path)
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(rgb, alpha)


class MLXSeedVR2Upscale(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXSeedVR2Upscale",
            display_name="MLX Upscale (SeedVR2 3B / 7B)",
            category="image/mlx",
            description="Native Apple Silicon MLX 1-step diffusion super-resolution and restoration using SeedVR2 via mflux.",
            inputs=[
                IO.Image.Input("image", tooltip="Input image (or batch of images) to upscale."),
                IO.Combo.Input(
                    "model",
                    options=list(_UPSCALER_MODELS.keys()),
                    default="SeedVR2 3B (MLX, 1-step diffusion)",
                ),
                IO.Combo.Input(
                    "quantize",
                    options=list(_QUANT_OPTIONS.keys()),
                    default="none (full precision)",
                ),
                IO.Combo.Input(
                    "scale_mode",
                    options=["scale_factor", "target_short_side"],
                    default="scale_factor",
                    tooltip="Scale by a multiplier (e.g. 2x) or set an exact short-side pixel target (e.g. 2160 for 4K).",
                ),
                IO.Float.Input(
                    "scale_factor",
                    default=2.0,
                    min=1.0,
                    max=4.0,
                    step=0.5,
                    tooltip="Multiplier when scale_mode = scale_factor.",
                ),
                IO.Int.Input(
                    "target_short_side",
                    default=2160,
                    min=512,
                    max=4320,
                    step=16,
                    tooltip="Target shortest side in pixels when scale_mode = target_short_side (e.g. 1080, 1440, 2160).",
                ),
                IO.Float.Input(
                    "softness",
                    default=0.3,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Pre-downsampling softness (0.0 = sharpest, 0.3-0.5 = cleaner restoration without harsh skin artifacts).",
                ),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after upscaling.",
                ),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        model: str,
        quantize: str,
        scale_mode: str,
        scale_factor: float,
        target_short_side: int,
        softness: float,
        seed: int,
        unload_after: bool,
    ) -> IO.NodeOutput:
        import mlx.core as mx
        from mflux.utils.scale_factor import ScaleFactor

        family, config_method = _UPSCALER_MODELS[model]
        q_bits = _QUANT_OPTIONS[quantize]
        resolution: int | ScaleFactor = (
            ScaleFactor(float(scale_factor)) if scale_mode == "scale_factor" else int(target_short_side)
        )

        batch = image if image.ndim == 4 else image.unsqueeze(0)
        outputs: list[torch.Tensor] = []

        try:
            upscaler = _load_mflux_model(family, config_method, q_bits)
            for idx in range(batch.shape[0]):
                tmp_path = _write_pil_temp_png(_comfy_image_to_pil(batch[idx]))
                try:
                    result = upscaler.generate_image(
                        seed=int(seed) + idx,
                        image_path=tmp_path,
                        resolution=resolution,
                        softness=float(softness),
                    )
                    rgb, _ = _pil_to_comfy_image_and_mask(result.image)
                    outputs.append(rgb[0])
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
        finally:
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(torch.stack(outputs, dim=0))


_FILM_LOOK_PRESETS: dict[str, dict[str, float]] = {
    "None (Manual Only)": {},
    "Commercial Clean Punch": {"contrast": 1.12, "saturation": 1.08, "highlights_gain": 1.04, "shadows_lift": -0.015},
    "Teal & Orange Cinema": {"contrast": 1.16, "saturation": 1.06, "temperature": 0.14, "shadows_lift": -0.02, "split_teal_orange": 0.22},
    "Warm Golden Hour": {"exposure_ev": 0.08, "contrast": 1.08, "saturation": 1.10, "temperature": 0.24, "tint": 0.05},
    "Cool Luxury Tech": {"contrast": 1.15, "saturation": 0.90, "temperature": -0.18, "shadows_lift": -0.025, "highlights_gain": 1.05},
    "Kodak 2383 Warm Film": {"contrast": 1.18, "saturation": 1.04, "temperature": 0.10, "shadows_lift": 0.015, "split_teal_orange": 0.15, "film_grain": 0.025},
    "Matte Editorial Desat": {"contrast": 0.94, "saturation": 0.80, "shadows_lift": 0.045, "highlights_gain": 0.94},
}


def _list_cube_luts() -> list[str]:
    luts_dir = Path(os.path.abspath(folder_paths.models_dir)) / "luts"
    names = ["none"]
    if luts_dir.is_dir():
        for p in sorted(luts_dir.rglob("*.cube")):
            names.append(str(p.relative_to(luts_dir)))
    return names


def _load_cube_lut(lut_name: str) -> tuple[torch.Tensor, list[float], list[float]]:
    luts_root = Path(os.path.abspath(folder_paths.models_dir)) / "luts"
    lut_path = Path(os.path.abspath(luts_root / lut_name))
    if not lut_path.is_relative_to(luts_root) or not lut_path.is_file():
        raise FileNotFoundError(f"LUT file not found under {luts_root}: {lut_name}")

    size = 0
    domain_min = [0.0, 0.0, 0.0]
    domain_max = [1.0, 1.0, 1.0]
    rows: list[list[float]] = []

    with open(lut_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("TITLE"):
                continue
            if upper.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
                continue
            if upper.startswith("DOMAIN_MIN"):
                domain_min = [float(x) for x in line.split()[1:4]]
                continue
            if upper.startswith("DOMAIN_MAX"):
                domain_max = [float(x) for x in line.split()[1:4]]
                continue
            parts = line.split()
            if len(parts) == 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])

    if size <= 1 or len(rows) != size * size * size:
        raise ValueError(f"Invalid 3D .cube LUT {lut_name}: expected {size**3} entries, got {len(rows)}")

    # Adobe .cube ordering: R varies fastest, then G, then B -> shape (B, G, R, 3)
    table = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    # Permute to (1, 3, D=B, H=G, W=R) for F.grid_sample 3D trilinear lookup
    lut_tensor = torch.from_numpy(table).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    return lut_tensor, domain_min, domain_max


def _apply_3d_lut(img: torch.Tensor, lut_tensor: torch.Tensor, domain_min: list[float], domain_max: list[float]) -> torch.Tensor:
    # img: (B, H, W, 3) in [0, 1]
    device = img.device
    dmin = torch.tensor(domain_min, dtype=torch.float32, device=device)
    dmax = torch.tensor(domain_max, dtype=torch.float32, device=device)
    span = torch.clamp(dmax - dmin, min=1e-6)
    norm = ((img - dmin) / span).clamp(0.0, 1.0)
    # grid_sample expects coordinates (x=R, y=G, z=B) in [-1, 1]
    coords = norm * 2.0 - 1.0
    b, h, w, _ = coords.shape
    lut = lut_tensor.to(device=device, dtype=torch.float32)

    out_frames = []
    for i in range(b):
        grid = coords[i].reshape(1, 1, h, w, 3)
        sampled = F.grid_sample(lut, grid, mode="bilinear", padding_mode="border", align_corners=True)
        out_frames.append(sampled[0, :, 0, :, :].permute(1, 2, 0))
    return torch.stack(out_frames, dim=0)


class MLXColorGradeLUT(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXColorGradeLUT",
            display_name="Color Grade, 3D LUT & Film Grain",
            category="image/mlx",
            description="Commercial film look presets, Adobe .cube 3D LUT grading (from models/luts/), exposure/contrast/saturation/temp/tint, vignette, and deterministic per-frame film grain for images and video batches.",
            inputs=[
                IO.Image.Input("images"),
                IO.Combo.Input(
                    "film_look",
                    options=list(_FILM_LOOK_PRESETS.keys()),
                    default="Commercial Clean Punch",
                ),
                IO.Combo.Input(
                    "cube_lut",
                    options=_list_cube_luts(),
                    default="none",
                    tooltip="Optional .cube 3D LUT file placed in models/luts/.",
                ),
                IO.Float.Input("lut_strength", default=1.0, min=0.0, max=1.0, step=0.05),
                IO.Float.Input("exposure_ev", default=0.0, min=-3.0, max=3.0, step=0.05),
                IO.Float.Input("contrast", default=1.0, min=0.5, max=2.0, step=0.02),
                IO.Float.Input("saturation", default=1.0, min=0.0, max=2.0, step=0.02),
                IO.Float.Input("temperature", default=0.0, min=-1.0, max=1.0, step=0.02, tooltip="Negative = cooler blue, positive = warmer amber."),
                IO.Float.Input("tint", default=0.0, min=-1.0, max=1.0, step=0.02, tooltip="Negative = green, positive = magenta."),
                IO.Float.Input("shadows_lift", default=0.0, min=-0.25, max=0.25, step=0.01),
                IO.Float.Input("highlights_gain", default=1.0, min=0.5, max=1.5, step=0.02),
                IO.Float.Input("vignette", default=0.0, min=0.0, max=1.0, step=0.05),
                IO.Float.Input("film_grain", default=0.0, min=0.0, max=0.25, step=0.005),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        film_look: str,
        cube_lut: str,
        lut_strength: float,
        exposure_ev: float,
        contrast: float,
        saturation: float,
        temperature: float,
        tint: float,
        shadows_lift: float,
        highlights_gain: float,
        vignette: float,
        film_grain: float,
        seed: int,
    ) -> IO.NodeOutput:
        preset = _FILM_LOOK_PRESETS.get(film_look, {})
        x = images.to(torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        base = x

        exp = exposure_ev + preset.get("exposure_ev", 0.0)
        con = contrast * preset.get("contrast", 1.0)
        sat = saturation * preset.get("saturation", 1.0)
        temp = temperature + preset.get("temperature", 0.0)
        tnt = tint + preset.get("tint", 0.0)
        lift = shadows_lift + preset.get("shadows_lift", 0.0)
        gain = highlights_gain * preset.get("highlights_gain", 1.0)
        split_to = preset.get("split_teal_orange", 0.0)
        grain = film_grain + preset.get("film_grain", 0.0)

        if abs(exp) > 1e-6:
            x = x * (2.0 ** exp)
        if abs(lift) > 1e-6 or abs(gain - 1.0) > 1e-6:
            x = x * gain + lift * (1.0 - x.clamp(0.0, 1.0))
        if abs(con - 1.0) > 1e-6:
            x = (x - 0.5) * con + 0.5
        if abs(temp) > 1e-6 or abs(tnt) > 1e-6:
            wb = torch.tensor(
                [1.0 + 0.18 * temp + 0.08 * tnt, 1.0 - 0.12 * tnt, 1.0 - 0.18 * temp + 0.08 * tnt],
                dtype=torch.float32,
                device=x.device,
            )
            x = x * wb
        if split_to > 1e-6:
            luma = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]).clamp(0.0, 1.0).unsqueeze(-1)
            shadow_w = (1.0 - luma).pow(1.5)
            high_w = luma.pow(1.5)
            teal = torch.tensor([-0.08, 0.03, 0.09], dtype=torch.float32, device=x.device)
            orange = torch.tensor([0.09, 0.03, -0.07], dtype=torch.float32, device=x.device)
            x = x + split_to * (shadow_w * teal + high_w * orange)
        if abs(sat - 1.0) > 1e-6:
            luma = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]).unsqueeze(-1)
            x = luma + (x - luma) * sat

        x = x.clamp(0.0, 1.0)

        if cube_lut and cube_lut != "none" and lut_strength > 0.0:
            lut_t, dmin, dmax = _load_cube_lut(cube_lut)
            graded = _apply_3d_lut(x, lut_t, dmin, dmax)
            x = torch.lerp(x, graded, float(lut_strength))
        elif film_look != "None (Manual Only)" and lut_strength < 1.0:
            x = torch.lerp(base.clamp(0.0, 1.0), x, float(lut_strength))

        if vignette > 1e-6:
            _, h, w, _ = x.shape
            yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=torch.float32).unsqueeze(1)
            xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=torch.float32).unsqueeze(0)
            rad2 = (xx * xx + yy * yy).clamp(0.0, 2.0)
            vig = (1.0 - 0.55 * vignette * rad2).clamp(0.2, 1.0).unsqueeze(0).unsqueeze(-1)
            x = x * vig

        if grain > 1e-6:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            noise = torch.randn((x.shape[0], x.shape[1], x.shape[2], 1), generator=gen, dtype=torch.float32).to(x.device)
            # Midtone-weighted organic film grain (less noise in clipped whites/blacks)
            luma = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]).unsqueeze(-1)
            mid_mask = 4.0 * luma * (1.0 - luma)
            x = x + noise * float(grain) * (0.35 + 0.65 * mid_mask)

        return IO.NodeOutput(x.clamp(0.0, 1.0))


_FONT_CANDIDATES: dict[str, list[str]] = {
    "Impact (Classic Meme)": [
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/Library/Fonts/Impact.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Impact.ttf",
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    ],
    "Bold Sans (Reels / TikTok / X)": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "Heavy Sans (Arial Black)": [
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "Comic Sans (Shitpost)": [
        "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
        "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
}


def _load_meme_font(style: str, px_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px_size = max(12, int(px_size))
    for path in _FONT_CANDIDATES.get(style, []) + _FONT_CANDIDATES["Bold Sans (Reels / TikTok / X)"]:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, px_size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text_pixels(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> list[str]:
    lines: list[str] = []
    for para in text.splitlines():
        words = para.split()
        if not words:
            lines.append("")
            continue
        cur = words[0]
        for w in words[1:]:
            test = f"{cur} {w}"
            bbox = draw.textbbox((0, 0), test, font=font)
            if (bbox[2] - bbox[0]) <= max_width:
                cur = test
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def _parse_srt_entries(srt_text: str) -> list[tuple[float, float, str]]:
    pattern = re.compile(
        r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
    )
    entries: list[tuple[float, float, str]] = []
    blocks = re.split(r"\r?\n\r?\n+", (srt_text or "").strip())
    for blk in blocks:
        lines = [l.strip() for l in blk.splitlines() if l.strip()]
        if not lines:
            continue
        ts_idx = -1
        match = None
        for i, line in enumerate(lines):
            m = pattern.search(line)
            if m:
                ts_idx = i
                match = m
                break
        if match is None or ts_idx + 1 >= len(lines):
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = match.groups()
        t_start = int(h1) * 3600 + int(m1) * 60 + int(s1) + int(ms1.ljust(3, "0")) / 1000.0
        t_end = int(h2) * 3600 + int(m2) * 60 + int(s2) + int(ms2.ljust(3, "0")) / 1000.0
        caption = "\n".join(lines[ts_idx + 1 :]).strip()
        if caption:
            entries.append((t_start, max(t_end, t_start + 0.05), caption))
    return entries


class MLXMemeCaption(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXMemeCaption",
            display_name="Meme Caption & White Bar",
            category="image/mlx",
            description="Add viral White Header Bar captions (Reels/TikTok/X style) or Classic Top/Bottom Impact meme text to images or full video batches.",
            inputs=[
                IO.Image.Input("images"),
                IO.Combo.Input(
                    "layout",
                    options=[
                        "White Header Bar (Reels / TikTok / X)",
                        "Classic Impact (Top + Bottom)",
                    ],
                    default="White Header Bar (Reels / TikTok / X)",
                ),
                IO.String.Input(
                    "top_text",
                    default="POV: YOU JUST DISCOVERED LOCAL MLX",
                    multiline=True,
                    tooltip="Header bar text (White Header Bar mode) or top meme caption (Classic Impact mode).",
                ),
                IO.String.Input(
                    "bottom_text",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip="Bottom meme caption (used in Classic Impact mode).",
                ),
                IO.Combo.Input(
                    "font_style",
                    options=list(_FONT_CANDIDATES.keys()),
                    default="Bold Sans (Reels / TikTok / X)",
                ),
                IO.Float.Input(
                    "font_scale",
                    default=1.0,
                    min=0.4,
                    max=2.5,
                    step=0.05,
                    tooltip="Relative font size multiplier.",
                ),
                IO.Boolean.Input(
                    "all_caps",
                    default=False,
                    tooltip="Force UPPERCASE text (auto-recommended for Classic Impact).",
                ),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        layout: str,
        top_text: str,
        font_style: str,
        font_scale: float,
        all_caps: bool,
        bottom_text: str = "",
    ) -> IO.NodeOutput:
        x = images.to(torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        b, h, w, _ = x.shape

        top_str = (top_text or "").strip()
        bot_str = (bottom_text or "").strip()
        if all_caps:
            top_str = top_str.upper()
            bot_str = bot_str.upper()

        if layout.startswith("White Header Bar"):
            if not top_str:
                return IO.NodeOutput(x)
            font_px = max(18, int(round(w * 0.052 * float(font_scale))))
            font = _load_meme_font(font_style, font_px)
            pad_x = max(16, int(round(w * 0.05)))
            pad_y = max(18, int(round(font_px * 0.6)))
            scratch = Image.new("RGB", (w, 64), (255, 255, 255))
            draw = ImageDraw.Draw(scratch)
            lines = _wrap_text_pixels(draw, top_str, font, max(64, w - 2 * pad_x))
            line_h = int(round(font_px * 1.25))
            bar_h = max(int(round(h * 0.14)), pad_y * 2 + line_h * max(1, len(lines)))
            # Keep total height even for video codecs (H.264 / yuv420p)
            if (bar_h + h) % 2 != 0:
                bar_h += 1

            bar = Image.new("RGB", (w, bar_h), (255, 255, 255))
            bdraw = ImageDraw.Draw(bar)
            total_text_h = line_h * len(lines)
            y = (bar_h - total_text_h) // 2
            for line in lines:
                bbox = bdraw.textbbox((0, 0), line, font=font)
                tw = bbox[2] - bbox[0]
                bdraw.text(((w - tw) // 2, y), line, font=font, fill=(15, 15, 15))
                y += line_h

            bar_t = torch.from_numpy(np.asarray(bar, dtype=np.float32) / 255.0).to(x.device).unsqueeze(0).expand(b, -1, -1, -1)
            return IO.NodeOutput(torch.cat([bar_t, x], dim=1))

        # Classic Impact Top + Bottom overlay rendered once and composited across all frames
        font_px = max(20, int(round(h * 0.075 * float(font_scale))))
        font = _load_meme_font(font_style, font_px)
        stroke_w = max(2, int(round(font_px * 0.08)))
        pad_x = max(16, int(round(w * 0.04)))
        pad_y = max(14, int(round(h * 0.03)))

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        line_h = int(round(font_px * 1.15))

        if top_str:
            top_lines = _wrap_text_pixels(odraw, top_str, font, max(64, w - 2 * pad_x))
            y = pad_y
            for line in top_lines:
                bbox = odraw.textbbox((0, 0), line, font=font, stroke_width=stroke_w)
                tw = bbox[2] - bbox[0]
                odraw.text(
                    ((w - tw) // 2, y),
                    line,
                    font=font,
                    fill=(255, 255, 255, 255),
                    stroke_width=stroke_w,
                    stroke_fill=(0, 0, 0, 255),
                )
                y += line_h

        if bot_str:
            bot_lines = _wrap_text_pixels(odraw, bot_str, font, max(64, w - 2 * pad_x))
            total_h = line_h * len(bot_lines)
            y = max(pad_y, h - pad_y - total_h)
            for line in bot_lines:
                bbox = odraw.textbbox((0, 0), line, font=font, stroke_width=stroke_w)
                tw = bbox[2] - bbox[0]
                odraw.text(
                    ((w - tw) // 2, y),
                    line,
                    font=font,
                    fill=(255, 255, 255, 255),
                    stroke_width=stroke_w,
                    stroke_fill=(0, 0, 0, 255),
                )
                y += line_h

        ov_np = np.asarray(overlay, dtype=np.float32) / 255.0
        ov_rgb = torch.from_numpy(ov_np[..., :3]).to(x.device).unsqueeze(0)
        ov_a = torch.from_numpy(ov_np[..., 3:4]).to(x.device).unsqueeze(0)
        out = x * (1.0 - ov_a) + ov_rgb * ov_a
        return IO.NodeOutput(out.clamp(0.0, 1.0))


class MLXBurnSubtitles(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXBurnSubtitles",
            display_name="Burn Timed Subtitles (SRT)",
            category="image/mlx",
            description="Burn time-synced viral social captions (SRT from MLXTranscribe or manual SRT) directly onto video frames.",
            inputs=[
                IO.Image.Input("images"),
                IO.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=0.5),
                IO.String.Input(
                    "srt",
                    default="",
                    multiline=True,
                    tooltip="Connect MLXTranscribe.srt output or paste standard .srt captions.",
                ),
                IO.Combo.Input(
                    "style",
                    options=[
                        "Viral Bold Pop (Yellow)",
                        "Clean White Outline",
                        "Boxed Caption Bar",
                    ],
                    default="Viral Bold Pop (Yellow)",
                ),
                IO.Combo.Input(
                    "position",
                    options=["lower_third", "center", "bottom", "top"],
                    default="lower_third",
                ),
                IO.Float.Input("font_scale", default=1.0, min=0.4, max=2.5, step=0.05),
                IO.Boolean.Input("all_caps", default=True),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        fps: float,
        srt: str,
        style: str,
        position: str,
        font_scale: float,
        all_caps: bool,
    ) -> IO.NodeOutput:
        x = images.to(torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        entries = _parse_srt_entries(srt)
        if not entries:
            return IO.NodeOutput(x)

        b, h, w, _ = x.shape
        font_px = max(18, int(round(h * 0.058 * float(font_scale))))
        font_key = "Heavy Sans (Arial Black)" if style.startswith("Viral") else "Bold Sans (Reels / TikTok / X)"
        font = _load_meme_font(font_key, font_px)
        stroke_w = max(2, int(round(font_px * 0.09)))
        pad_x = max(20, int(round(w * 0.06)))
        line_h = int(round(font_px * 1.22))

        fill_rgba = (255, 232, 32, 255) if style.startswith("Viral") else (255, 255, 255, 255)
        draw_box = style == "Boxed Caption Bar"

        rendered_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        def get_overlay(cap_text: str) -> tuple[torch.Tensor, torch.Tensor]:
            if cap_text in rendered_cache:
                return rendered_cache[cap_text]
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)
            lines = _wrap_text_pixels(odraw, cap_text, font, max(64, w - 2 * pad_x))
            total_h = line_h * len(lines)
            if position == "top":
                y0 = max(16, int(round(h * 0.07)))
            elif position == "center":
                y0 = (h - total_h) // 2
            elif position == "bottom":
                y0 = max(16, h - int(round(h * 0.06)) - total_h)
            else:
                y0 = max(16, int(round(h * 0.74)) - total_h // 2)

            if draw_box and lines:
                max_lw = max(odraw.textbbox((0, 0), ln, font=font)[2] for ln in lines)
                bx0 = max(8, (w - max_lw) // 2 - 18)
                bx1 = min(w - 8, (w + max_lw) // 2 + 18)
                by0 = max(8, y0 - 12)
                by1 = min(h - 8, y0 + total_h + 12)
                odraw.rounded_rectangle([bx0, by0, bx1, by1], radius=12, fill=(0, 0, 0, 190))

            y = y0
            for ln in lines:
                bbox = odraw.textbbox((0, 0), ln, font=font, stroke_width=0 if draw_box else stroke_w)
                tw = bbox[2] - bbox[0]
                tx = (w - tw) // 2
                if not draw_box:
                    # Drop shadow for crisp readability on bright meme footage
                    odraw.text((tx + 2, y + 3), ln, font=font, fill=(0, 0, 0, 210), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 210))
                odraw.text(
                    (tx, y),
                    ln,
                    font=font,
                    fill=fill_rgba,
                    stroke_width=0 if draw_box else stroke_w,
                    stroke_fill=(0, 0, 0, 255),
                )
                y += line_h

            ov_np = np.asarray(overlay, dtype=np.float32) / 255.0
            pair = (torch.from_numpy(ov_np[..., :3]).to(x.device), torch.from_numpy(ov_np[..., 3:4]).to(x.device))
            rendered_cache[cap_text] = pair
            return pair

        out = x.clone()
        fps_f = max(1.0, float(fps))
        for i in range(b):
            t = i / fps_f
            active = ""
            for t0, t1, cap in entries:
                if t0 <= t < t1:
                    active = cap.upper() if all_caps else cap
                    break
            if active:
                rgb, alpha = get_overlay(active)
                out[i] = out[i] * (1.0 - alpha) + rgb * alpha

        return IO.NodeOutput(out.clamp(0.0, 1.0))


class MLXMemeFX(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXMemeFX",
            display_name="Meme Video FX (Zoom / Freeze / Deep-Fry / VHS)",
            category="image/mlx",
            description="Comedic meme effects for images and video batches: dramatic zoom-in, record-scratch B&W freeze frame, deep-fry saturation/sharpen, and retro VHS/CRT glitch.",
            inputs=[
                IO.Image.Input("images"),
                IO.Combo.Input(
                    "effect",
                    options=[
                        "Dramatic Zoom-In",
                        "Freeze-Frame B&W (Record Scratch)",
                        "Deep-Fry (Crispy Meme)",
                        "VHS / Retro CRT Glitch",
                        "None (Passthrough)",
                    ],
                    default="Dramatic Zoom-In",
                ),
                IO.Float.Input("intensity", default=0.6, min=0.0, max=1.0, step=0.05),
                IO.Float.Input(
                    "freeze_at_pct",
                    default=0.6,
                    min=0.0,
                    max=0.95,
                    step=0.05,
                    tooltip="Where in the clip (0.0-0.95) to trigger the Freeze-Frame B&W punchline.",
                ),
                IO.Float.Input(
                    "zoom_center_x",
                    default=0.5,
                    min=0.1,
                    max=0.9,
                    step=0.05,
                    tooltip="Horizontal zoom target (0.5 = center).",
                ),
                IO.Float.Input(
                    "zoom_center_y",
                    default=0.45,
                    min=0.1,
                    max=0.9,
                    step=0.05,
                    tooltip="Vertical zoom target (0.45 = face area).",
                ),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        effect: str,
        intensity: float,
        freeze_at_pct: float,
        zoom_center_x: float,
        zoom_center_y: float,
        seed: int,
    ) -> IO.NodeOutput:
        x = images.to(torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if effect == "None (Passthrough)" or intensity <= 0.0:
            return IO.NodeOutput(x.clamp(0.0, 1.0))

        b, h, w, _ = x.shape

        def zoom_frame(frame_hwc: torch.Tensor, scale: float) -> torch.Tensor:
            if scale <= 1.001:
                return frame_hwc
            crop_h = max(16, int(round(h / scale)))
            crop_w = max(16, int(round(w / scale)))
            cy = int(round(zoom_center_y * h))
            cx = int(round(zoom_center_x * w))
            y0 = max(0, min(h - crop_h, cy - crop_h // 2))
            x0 = max(0, min(w - crop_w, cx - crop_w // 2))
            cropped = frame_hwc[y0 : y0 + crop_h, x0 : x0 + crop_w, :].permute(2, 0, 1).unsqueeze(0)
            resized = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)
            return resized[0].permute(1, 2, 0)

        if effect == "Dramatic Zoom-In":
            max_scale = 1.0 + 1.2 * float(intensity)
            frames = []
            for i in range(b):
                frac = i / max(1, b - 1) if b > 1 else 1.0
                scale = 1.0 + (max_scale - 1.0) * (frac * frac)
                frames.append(zoom_frame(x[i], scale))
            return IO.NodeOutput(torch.stack(frames, dim=0).clamp(0.0, 1.0))

        if effect == "Freeze-Frame B&W (Record Scratch)":
            freeze_idx = min(b - 1, max(0, int(round(freeze_at_pct * (b - 1)))))
            frozen = x[freeze_idx]
            luma = (0.2126 * frozen[..., 0] + 0.7152 * frozen[..., 1] + 0.0722 * frozen[..., 2]).unsqueeze(-1)
            bw = luma.expand(-1, -1, 3)
            # High-contrast dramatic vignette on frozen B&W punchline
            bw = ((bw - 0.5) * (1.0 + 0.45 * intensity) + 0.5).clamp(0.0, 1.0)
            frames = []
            tail_len = max(1, b - freeze_idx - 1)
            for i in range(b):
                if i < freeze_idx:
                    frames.append(x[i])
                else:
                    prog = (i - freeze_idx) / tail_len
                    scale = 1.0 + (0.35 * intensity) * prog
                    frames.append(zoom_frame(bw, scale))
            return IO.NodeOutput(torch.stack(frames, dim=0).clamp(0.0, 1.0))

        if effect == "Deep-Fry (Crispy Meme)":
            k = float(intensity)
            luma = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]).unsqueeze(-1)
            out = luma + (x - luma) * (1.0 + 2.8 * k)
            out = (out - 0.5) * (1.0 + 1.6 * k) + 0.5
            # Unsharp-mask crispiness
            nchw = out.clamp(0.0, 1.0).permute(0, 3, 1, 2)
            blur = F.avg_pool2d(F.pad(nchw, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
            out = (nchw + (nchw - blur) * (2.5 * k)).permute(0, 2, 3, 1)
            # Slight posterization + warm red/yellow push
            levels = max(6.0, 32.0 - 22.0 * k)
            out = torch.round(out.clamp(0.0, 1.0) * levels) / levels
            warm = torch.tensor([1.0 + 0.18 * k, 1.0 + 0.06 * k, 1.0 - 0.14 * k], device=x.device)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            noise = torch.randn((b, h, w, 3), generator=gen).to(x.device) * (0.06 * k)
            return IO.NodeOutput((out * warm + noise).clamp(0.0, 1.0))

        # VHS / Retro CRT Glitch
        k = float(intensity)
        shift = max(1, int(round(w * 0.012 * k)))
        out = x.clone()
        out[..., 0] = torch.roll(x[..., 0], shifts=shift, dims=2)
        out[..., 2] = torch.roll(x[..., 2], shifts=-shift, dims=2)
        # CRT horizontal scanlines
        scan = torch.ones((1, h, 1, 1), device=x.device, dtype=torch.float32)
        scan[:, 1::2, :, :] = 1.0 - 0.28 * k
        out = out * scan
        # Tracking noise + slight desat/green-magenta VHS tint
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn((b, h, w, 1), generator=gen).to(x.device) * (0.08 * k)
        out = out + noise
        # Occasional VHS horizontal jitter bar
        for i in range(b):
            bar_y = (int(seed) * 17 + i * 37) % max(1, h - 12)
            bar_h = max(4, int(round(h * 0.025 * k)))
            out[i, bar_y : min(h, bar_y + bar_h)] = torch.roll(
                out[i, bar_y : min(h, bar_y + bar_h)], shifts=shift * 2, dims=1
            )
        return IO.NodeOutput(out.clamp(0.0, 1.0))


def _extract_rgba_frames(
    images: torch.Tensor,
    masks: torch.Tensor | None,
    alpha_mode: str,
    luma_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb_u8 [N,H,W,3], alpha_f32 [N,H,W]) using mask, corner bg chroma, or luma (for fire/magic VFX)."""
    x = images[:, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0)
    n, h, w, _ = x.shape

    if masks is not None:
        m = masks.detach().cpu().to(torch.float32)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        if m.shape[0] != n:
            m = m[0:1].expand(n, -1, -1)
        if int(m.shape[1]) != h or int(m.shape[2]) != w:
            m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
        alpha = m.clamp(0.0, 1.0).numpy()
    elif alpha_mode == "Luma Key (Fire / Magic VFX on Black)":
        luma = (0.2126 * x[:, :, :, 0] + 0.7152 * x[:, :, :, 1] + 0.0722 * x[:, :, :, 2]).numpy()
        t = float(luma_threshold)
        alpha = np.clip((luma - t) / max(1e-4, 1.0 - t), 0.0, 1.0)
    elif alpha_mode == "Auto Background Key (Solid Corners)":
        x_np = x.numpy()
        alpha = np.ones((n, h, w), dtype=np.float32)
        for i in range(n):
            corners = np.stack([x_np[i, 0, 0], x_np[i, 0, -1], x_np[i, -1, 0], x_np[i, -1, -1]], axis=0)
            bg = corners.mean(axis=0, keepdims=True)[None, :, :]
            dist = np.max(np.abs(x_np[i] - bg), axis=-1)
            t = max(0.02, float(luma_threshold))
            alpha[i] = np.clip((dist - t) / max(0.04, t), 0.0, 1.0)
    else:
        alpha = np.ones((n, h, w), dtype=np.float32)

    rgb_u8 = np.clip(np.round(x.numpy() * 255.0), 0, 255).astype(np.uint8)
    return rgb_u8, alpha.astype(np.float32)


class MLXSpriteSheetAndFlipbook(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXSpriteSheetAndFlipbook",
            display_name="Game Sprite Sheet & VFX Flipbook Packer",
            category="image/mlx",
            description=(
                "Packs any animation frame batch into a pivot-aligned RGBA sprite sheet or looping VFX flipbook "
                "(Unreal Niagara / Unity VFX Graph / Godot SpriteFrames / Phaser) with matching atlas JSON."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Animation frame batch (e.g. LTX-2 video frames or edited sprites)."),
                IO.Int.Input("columns", default=4, min=1, max=16, step=1),
                IO.Int.Input("rows", default=4, min=1, max=16, step=1),
                IO.Int.Input("cell_size", default=256, min=32, max=1024, step=32),
                IO.Combo.Input(
                    "pivot_align",
                    options=[
                        "Bottom Center (Characters — No Foot Jitter)",
                        "Center (VFX Explosions / Spells)",
                        "None (Full Frame Resize)",
                    ],
                    default="Bottom Center (Characters — No Foot Jitter)",
                ),
                IO.Combo.Input(
                    "alpha_mode",
                    options=[
                        "Auto Background Key (Solid Corners)",
                        "Luma Key (Fire / Magic VFX on Black)",
                        "Opaque (No Keying)",
                    ],
                    default="Auto Background Key (Solid Corners)",
                ),
                IO.Float.Input("key_threshold", default=0.06, min=0.0, max=0.5, step=0.01),
                IO.Float.Input("padding_fraction", default=0.06, min=0.0, max=0.3, step=0.01),
                IO.Boolean.Input("save_rgba_and_json", default=True),
                IO.String.Input("filename_prefix", default="game_2d/flipbook"),
                IO.Mask.Input("masks", optional=True, tooltip="Optional per-frame alpha masks (1.0 = opaque foreground)."),
            ],
            outputs=[
                IO.Image.Output(display_name="sprite_sheet_rgb"),
                IO.Mask.Output(display_name="sprite_sheet_alpha"),
                IO.String.Output(display_name="atlas_json"),
                IO.String.Output(display_name="saved_paths"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        columns: int,
        rows: int,
        cell_size: int,
        pivot_align: str,
        alpha_mode: str,
        key_threshold: float,
        padding_fraction: float,
        save_rgba_and_json: bool,
        filename_prefix: str,
        masks: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        cols, rws, cell = int(columns), int(rows), int(cell_size)
        total_slots = cols * rws
        n_in = int(images.shape[0])
        # Uniformly sample frames to fit cols * rows cleanly
        if n_in >= total_slots:
            idxs = np.linspace(0, n_in - 1, total_slots, dtype=np.int64)
            sel_img = images[idxs]
            sel_msk = masks[idxs] if (masks is not None and masks.shape[0] >= n_in) else masks
        else:
            sel_img = images
            sel_msk = masks

        rgb_u8, alpha_f = _extract_rgba_frames(sel_img, sel_msk, alpha_mode, key_threshold)
        n_frames = rgb_u8.shape[0]
        sheet_w, sheet_h = cols * cell, rws * cell
        sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))
        pad_px = int(round(cell * float(padding_fraction)))
        inner = max(8, cell - 2 * pad_px)

        frames_meta = {}
        for fi in range(min(n_frames, total_slots)):
            a_u8 = np.clip(np.round(alpha_f[fi] * 255.0), 0, 255).astype(np.uint8)
            rgba = np.concatenate([rgb_u8[fi], a_u8[:, :, None]], axis=-1)
            pil_f = Image.fromarray(rgba, mode="RGBA")

            if pivot_align != "None (Full Frame Resize)":
                ys, xs = np.where(a_u8 > 16)
                if ys.size > 0:
                    pil_crop = pil_f.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
                else:
                    pil_crop = pil_f
                cw, ch = pil_crop.size
                scale = min(inner / max(1, cw), inner / max(1, ch))
                nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
                resized = pil_crop.resize((nw, nh), Image.Resampling.LANCZOS)
                ox = (cell - nw) // 2
                oy = (cell - pad_px - nh) if "Bottom Center" in pivot_align else (cell - nh) // 2
            else:
                resized = pil_f.resize((cell, cell), Image.Resampling.LANCZOS)
                ox, oy = 0, 0

            col_i = fi % cols
            row_i = fi // cols
            cx, cy = col_i * cell, row_i * cell
            sheet.paste(resized, (cx + ox, cy + oy), resized)
            frames_meta[f"frame_{fi:03d}"] = {
                "frame": {"x": cx, "y": cy, "w": cell, "h": cell},
                "rotated": False,
                "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": cell, "h": cell},
                "sourceSize": {"w": cell, "h": cell},
                "pivot": {"x": 0.5, "y": 1.0 if "Bottom Center" in pivot_align else 0.5},
            }

        atlas_dict = {
            "frames": frames_meta,
            "meta": {
                "app": "ComfyUI MLX Vision Studio",
                "size": {"w": sheet_w, "h": sheet_h},
                "grid": {"columns": cols, "rows": rws, "cell_size": cell, "frame_count": min(n_frames, total_slots)},
                "scale": "1",
            },
        }
        atlas_json = json.dumps(atlas_dict, indent=2)

        saved_paths: list[str] = []
        if save_rgba_and_json:
            out_dir = folder_paths.get_output_directory()
            full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, sheet_w, sheet_h)
            os.makedirs(full_folder, exist_ok=True)
            png_path = os.path.join(full_folder, f"{base}_{counter:05d}_{cols}x{rws}.png")
            json_path = os.path.join(full_folder, f"{base}_{counter:05d}_{cols}x{rws}.json")
            sheet.save(png_path, format="PNG")
            with open(json_path, "w", encoding="utf-8") as f:
                f.write(atlas_json)
            saved_paths = [png_path, json_path]

        sheet_np = np.asarray(sheet, dtype=np.float32) / 255.0
        rgb_out = torch.from_numpy(sheet_np[:, :, :3]).unsqueeze(0)
        alpha_out = torch.from_numpy(sheet_np[:, :, 3]).unsqueeze(0)
        return IO.NodeOutput(rgb_out, alpha_out, atlas_json, " | ".join(saved_paths))


class MLXGameIconPacker(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXGameIconPacker",
            display_name="Game UI / Inventory Icon Packer (RGBA)",
            category="image/mlx",
            description=(
                "Cleans, trims, centers, adds optional crisp UI outline & drop-shadow, and exports power-of-two "
                "transparent RGBA game icons (64/128/256/512px) for inventory, skills, and HUD panels."
            ),
            inputs=[
                IO.Image.Input("images"),
                IO.Combo.Input("icon_size", options=["64", "128", "256", "512"], default="256"),
                IO.Float.Input("margin_fraction", default=0.10, min=0.0, max=0.35, step=0.01),
                IO.Combo.Input(
                    "alpha_mode",
                    options=[
                        "Auto Background Key (Solid Corners)",
                        "Luma Key (Fire / Magic VFX on Black)",
                        "Opaque (No Keying)",
                    ],
                    default="Auto Background Key (Solid Corners)",
                ),
                IO.Float.Input("key_threshold", default=0.06, min=0.0, max=0.5, step=0.01),
                IO.Int.Input("outline_px", default=2, min=0, max=12, step=1),
                IO.Boolean.Input("add_drop_shadow", default=True),
                IO.Boolean.Input("save_rgba_pngs", default=True),
                IO.String.Input("filename_prefix", default="game_2d/icons/icon"),
                IO.Mask.Input("masks", optional=True),
            ],
            outputs=[
                IO.Image.Output(display_name="icons_rgb"),
                IO.Mask.Output(display_name="icons_alpha"),
                IO.String.Output(display_name="saved_paths"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        icon_size: str,
        margin_fraction: float,
        alpha_mode: str,
        key_threshold: float,
        outline_px: int,
        add_drop_shadow: bool,
        save_rgba_pngs: bool,
        filename_prefix: str,
        masks: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        size = int(icon_size)
        pad = int(round(size * float(margin_fraction)))
        inner = max(8, size - 2 * pad)
        rgb_u8, alpha_f = _extract_rgba_frames(images, masks, alpha_mode, key_threshold)

        out_rgb_list = []
        out_a_list = []
        saved_paths = []
        out_dir = folder_paths.get_output_directory()
        full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, size, size)
        if save_rgba_pngs:
            os.makedirs(full_folder, exist_ok=True)

        for i in range(rgb_u8.shape[0]):
            a_u8 = np.clip(np.round(alpha_f[i] * 255.0), 0, 255).astype(np.uint8)
            pil_f = Image.fromarray(np.concatenate([rgb_u8[i], a_u8[:, :, None]], axis=-1), mode="RGBA")
            ys, xs = np.where(a_u8 > 16)
            pil_crop = pil_f.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)) if ys.size > 0 else pil_f
            cw, ch = pil_crop.size
            scale = min(inner / max(1, cw), inner / max(1, ch))
            nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
            resized = pil_crop.resize((nw, nh), Image.Resampling.LANCZOS)

            canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            ox, oy = (size - nw) // 2, (size - nh) // 2
            fg_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            fg_layer.paste(resized, (ox, oy), resized)
            fg_alpha = fg_layer.getchannel("A")

            if add_drop_shadow:
                sh_a = fg_alpha.filter(ImageFilter.GaussianBlur(radius=max(1.5, size * 0.025)))
                sh_a = sh_a.point(lambda v: int(v * 0.55))
                shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
                shadow.putalpha(sh_a)
                canvas.alpha_composite(shadow, (max(1, size // 64), max(2, size // 42)))

            if int(outline_px) > 0:
                dil = fg_alpha.filter(ImageFilter.MaxFilter(size=int(outline_px) * 2 + 1))
                outline = Image.new("RGBA", (size, size), (12, 12, 16, 255))
                outline.putalpha(dil)
                canvas.alpha_composite(outline)

            canvas.alpha_composite(fg_layer)

            if save_rgba_pngs:
                path = os.path.join(full_folder, f"{base}_{counter + i:05d}_{size}px.png")
                canvas.save(path, format="PNG")
                saved_paths.append(path)

            arr = np.asarray(canvas, dtype=np.float32) / 255.0
            out_rgb_list.append(arr[:, :, :3])
            out_a_list.append(arr[:, :, 3])

        return IO.NodeOutput(
            torch.from_numpy(np.stack(out_rgb_list, axis=0)),
            torch.from_numpy(np.stack(out_a_list, axis=0)),
            " | ".join(saved_paths),
        )


class MLXVLMAnalyze(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXVLMAnalyze",
            display_name="MLX Vision-Language Prompt & Caption (Qwen3-VL)",
            category="image/mlx",
            description=(
                "Local Apple Silicon MLX vision-language model (Qwen3-VL / Qwen2.5-VL via mlx-vlm): inspects any "
                "image or video batch and writes LTX-2.3 video prompts, MOSS/Foley SFX prompts, Qwen-Image edit "
                "descriptions, game asset JSON metadata, or LoRA training captions — zero external APIs."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Single image or video frame batch to analyze."),
                IO.Combo.Input(
                    "model",
                    options=list(VLM_MODELS.keys()),
                    default=list(VLM_MODELS.keys())[0],
                ),
                IO.Combo.Input(
                    "preset",
                    options=list(VLM_PRESETS.keys()),
                    default=list(VLM_PRESETS.keys())[0],
                ),
                IO.String.Input(
                    "custom_prompt",
                    default="",
                    multiline=True,
                    tooltip="Used as full prompt when preset='Custom Prompt', or appended as extra guidance otherwise.",
                ),
                IO.Int.Input("max_tokens", default=256, min=16, max=2048, step=16),
                IO.Float.Input("temperature", default=0.3, min=0.0, max=1.5, step=0.05),
                IO.Int.Input("max_frames", default=4, min=1, max=8, step=1, tooltip="Max keyframes sampled when given a video batch."),
                IO.Boolean.Input("unload_after", default=True),
                IO.String.Input("custom_model", default="", optional=True, tooltip="Optional mlx-community HF repo or local path override."),
            ],
            outputs=[
                IO.String.Output(display_name="text"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        model: str,
        preset: str,
        custom_prompt: str,
        max_tokens: int,
        temperature: float,
        max_frames: int,
        unload_after: bool,
        custom_model: str = "",
    ) -> IO.NodeOutput:
        text = run_vlm_analyze_mlx(
            images=images,
            model_choice=model,
            preset=preset,
            custom_prompt=custom_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            max_frames=max_frames,
            custom_model=custom_model,
            cache=_MODEL_CACHE,
            unload_after=unload_after,
        )
        return IO.NodeOutput(text)


class MLXImageToSVG(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXImageToSVG",
            display_name="Image to Scalable Vector SVG (vtracer)",
            category="image/mlx",
            description=(
                "Converts logos, badges, icons, silhouettes, and illustrations into crisp scalable vector .svg "
                "files locally via vtracer (zero external APIs)."
            ),
            inputs=[
                IO.Image.Input("image"),
                IO.Combo.Input("color_mode", options=["Color", "Binary / Silhouette"], default="Color"),
                IO.Combo.Input(
                    "preset",
                    options=["Logo / Crisp Vector", "Simple Flat Icon", "Detailed Illustration"],
                    default="Logo / Crisp Vector",
                ),
                IO.Int.Input("filter_speckle", default=4, min=0, max=64, step=1),
                IO.Int.Input("color_precision", default=6, min=1, max=8, step=1),
                IO.Int.Input("max_colors", default=0, min=0, max=64, step=1, tooltip="0 = auto unlimited colors."),
                IO.Boolean.Input("save_svg", default=True),
                IO.String.Input("filename_prefix", default="game_2d/svg/logo"),
            ],
            outputs=[
                IO.String.Output(display_name="svg_code"),
                IO.String.Output(display_name="svg_path"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        color_mode: str,
        preset: str,
        filter_speckle: int,
        color_precision: int,
        max_colors: int,
        save_svg: bool,
        filename_prefix: str,
    ) -> IO.NodeOutput:
        svg_code, svg_path = convert_image_to_svg(
            image=image,
            color_mode=color_mode,
            preset=preset,
            filter_speckle=filter_speckle,
            color_precision=color_precision,
            max_colors=max_colors,
            save_svg=save_svg,
            filename_prefix=filename_prefix,
        )
        return IO.NodeOutput(svg_code, svg_path)


class MLXAutoTileBuilder(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXAutoTileBuilder",
            display_name="2D Auto-Tile / Wang & 47-Tile Blob Tileset Builder",
            category="image/mlx",
            description=(
                "Builds a complete 16-tile (4x4) or 47-tile Blob bitmask (8x6) 2D auto-tileset PNG + JSON lookup "
                "from any seamless fill texture (and optional border texture) for Godot TileMapLayer / Unity RuleTile."
            ),
            inputs=[
                IO.Image.Input("fill_texture", tooltip="Seamless inner terrain/floor texture (e.g. grass, stone, water)."),
                IO.Combo.Input("tile_size", options=["64", "128", "256"], default="128"),
                IO.Combo.Input(
                    "layout",
                    options=[
                        "47-Tile Blob Bitmask (8x6 — Godot/Unity)",
                        "16-Tile Cardinal Wang (4x4)",
                    ],
                    default="47-Tile Blob Bitmask (8x6 — Godot/Unity)",
                ),
                IO.Float.Input("border_thickness", default=0.18, min=0.05, max=0.40, step=0.01),
                IO.Float.Input("edge_softness", default=0.25, min=0.05, max=1.0, step=0.05),
                IO.Boolean.Input("save_tileset_and_json", default=True),
                IO.String.Input("filename_prefix", default="game_2d/tilesets/terrain"),
                IO.Image.Input("border_texture", optional=True, tooltip="Optional outer terrain/dirt/wall texture (omit for transparent RGBA edges)."),
            ],
            outputs=[
                IO.Image.Output(display_name="tileset_rgb"),
                IO.Mask.Output(display_name="tileset_alpha"),
                IO.String.Output(display_name="bitmask_json"),
                IO.String.Output(display_name="saved_paths"),
            ],
        )

    @classmethod
    def execute(
        cls,
        fill_texture: torch.Tensor,
        tile_size: str,
        layout: str,
        border_thickness: float,
        edge_softness: float,
        save_tileset_and_json: bool,
        filename_prefix: str,
        border_texture: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        rgb, alpha, meta_j, paths = build_auto_tileset(
            fill_texture=fill_texture,
            border_texture=border_texture,
            tile_size=int(tile_size),
            layout=layout,
            border_thickness=border_thickness,
            edge_softness=edge_softness,
            save_tileset_and_json=save_tileset_and_json,
            filename_prefix=filename_prefix,
        )
        return IO.NodeOutput(rgb, alpha, meta_j, paths)


class MLXMultiShotAssembler(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXMultiShotAssembler",
            display_name="Multi-Shot Commercial & Trailer Video Assembler",
            category="image/mlx",
            description=(
                "Assembles 1–6 video clips or still storyboard shots into one aspect-matched sequence with "
                "Hard Cut, Crossfade, Dip to Black/White, or Wipe transitions + intro/outro fades — wire into "
                "MLXColorGradeLUT -> MLXBurnSubtitles -> CreateVideo -> SaveVideo."
            ),
            inputs=[
                IO.Image.Input("shot_1"),
                IO.Combo.Input(
                    "transition",
                    options=["Crossfade", "Hard Cut", "Dip to Black", "Dip to White", "Wipe Left"],
                    default="Crossfade",
                ),
                IO.Int.Input("transition_frames", default=12, min=0, max=48, step=1),
                IO.Int.Input("target_width", default=0, min=0, max=4096, step=2, tooltip="0 = auto match shot_1 width."),
                IO.Int.Input("target_height", default=0, min=0, max=4096, step=2, tooltip="0 = auto match shot_1 height."),
                IO.Int.Input("still_hold_frames", default=48, min=1, max=240, step=1, tooltip="Frames to hold if a shot input is a single still image."),
                IO.Int.Input("fade_in_frames", default=8, min=0, max=60, step=1),
                IO.Int.Input("fade_out_frames", default=12, min=0, max=60, step=1),
                IO.Image.Input("shot_2", optional=True),
                IO.Image.Input("shot_3", optional=True),
                IO.Image.Input("shot_4", optional=True),
                IO.Image.Input("shot_5", optional=True),
                IO.Image.Input("shot_6", optional=True),
            ],
            outputs=[
                IO.Image.Output(display_name="assembled_frames"),
                IO.Int.Output(display_name="total_frames"),
            ],
        )

    @classmethod
    def execute(
        cls,
        shot_1: torch.Tensor,
        transition: str,
        transition_frames: int,
        target_width: int,
        target_height: int,
        still_hold_frames: int,
        fade_in_frames: int,
        fade_out_frames: int,
        shot_2: torch.Tensor | None = None,
        shot_3: torch.Tensor | None = None,
        shot_4: torch.Tensor | None = None,
        shot_5: torch.Tensor | None = None,
        shot_6: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        shots = [s for s in (shot_1, shot_2, shot_3, shot_4, shot_5, shot_6) if s is not None]
        frames, count = assemble_multishot_sequence(
            shots=shots,
            transition=transition,
            transition_frames=transition_frames,
            target_width=target_width,
            target_height=target_height,
            still_hold_frames=still_hold_frames,
            fade_in_frames=fade_in_frames,
            fade_out_frames=fade_out_frames,
        )
        return IO.NodeOutput(frames, count)


class MLXVisionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            MLXImageGenerate,
            MLXImageEdit,
            MLXSeedVR2Upscale,
            MLXColorGradeLUT,
            MLXMemeCaption,
            MLXBurnSubtitles,
            MLXMemeFX,
            MLXSpriteSheetAndFlipbook,
            MLXGameIconPacker,
            MLXVLMAnalyze,
            MLXImageToSVG,
            MLXAutoTileBuilder,
            MLXMultiShotAssembler,
        ]


async def comfy_entrypoint() -> MLXVisionExtension:
    return MLXVisionExtension()
