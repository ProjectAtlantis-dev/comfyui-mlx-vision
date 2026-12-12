"""ComfyUI-MLX-Vision: Native Apple Silicon MLX image generation, multi-reference editing, SeedVR2 upscaling, and commercial color grading / 3D LUT finishing."""

from __future__ import annotations

import gc
import os
import tempfile
from pathlib import Path
from typing import Any

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import ComfyExtension, IO
from PIL import Image
from typing_extensions import override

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


class MLXVisionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [MLXImageGenerate, MLXImageEdit, MLXSeedVR2Upscale, MLXColorGradeLUT]


async def comfy_entrypoint() -> MLXVisionExtension:
    return MLXVisionExtension()
