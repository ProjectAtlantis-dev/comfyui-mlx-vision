# ComfyUI-MLX-Vision

Unified Apple Silicon (Metal / MLX) visual studio node pack for ComfyUI — powered by [`mflux`](https://github.com/filipstrand/mflux) with a shared MLX cache manager so switching between generation, editing, and upscaling frees unified Metal RAM automatically.

## Nodes (`image/mlx`)

### 1. `MLX Image Generate` (`MLXImageGenerate`)
- **Qwen-Image 2.1 Turbo (MLX, 8 steps)** (`Qwen/Qwen-Image-2.1-Turbo`) — crisp text rendering & photorealism (`>= 1024px`, multiple of 32).
- **Z-Image Turbo (MLX, 9 steps)** (`Tongyi-MAI/Z-Image-Turbo`) — ultra-fast 9-step photorealistic T2I.
- **FLUX.2 Klein 4B (MLX, 4 steps)** (`black-forest-labs/FLUX.2-klein-4B`) — blazing-fast 4-step T2I.
- **FLUX.2 Klein 9B / FLUX.3 Klein** — also selectable when logged into HuggingFace with license accepted.

### 2. `MLX Image Edit` (`MLXImageEdit`)
- **Qwen-Image 2.1 Turbo Edit (MLX, 8 steps, RGBA)** — instruction-based editing, multi-reference compositing (up to 3 images), relighting, optional mask inpainting, prefix KV caching, and native **RGBA** output (`image` + `alpha_mask`).
- **FLUX.2 Klein 4B / 9B Edit & FLUX.3 Klein Edit** — fast reference-conditioned edits.

### 3. `MLX Upscale (SeedVR2 3B / 7B)` (`MLXSeedVR2Upscale`)
- Native Apple Metal **SeedVR2** 1-step diffusion super-resolution and restoration (`numz/SeedVR2_comfyUI`).
- Supports `scale_factor` (`2x`, `3x`, `4x`) or `target_short_side` (`1080`, `1440`, `2160`), plus `softness` (`0.3–0.5` recommended for natural portraits without over-sharpened skin).

### 4. `MLX Comfy Tatami PBR (5 Maps)` (`MLXComfyTatamiPBR`)
- Native Apple Silicon **MLX** port of [`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Apache-2.0) — turns any surface photo or generated texture into all **5 matched PBR maps** (`basecolor`, `normal`, `height`, `roughness`, `ao`) from **one single node**.
- Runs the 60-layer `Qwen-Image-Edit-2509` transformer in **8-bit MLX** (`~24 GB` peak RAM, `0.99993` correlation with BF16) or **4-bit MLX** (`~13 GB` RAM for 32 GB Macs) with dynamic zero-reload LoRA switching (**`~2.65s/map`** warm on M1 Ultra — **6.6× faster** than BF16 MPS!).
- Automatically uses local `models/diffusion_models/qwen_image_edit_2509_bf16.safetensors` if present, or auto-downloads pre-quantized `mflux-community/qwen-image-edit-2509-mflux-q{8,4}` transformer shards + `Comfy-Org/Comfy-Tatami` LoRAs/VAEs/embeddings on first run.

### 5. `Color Grade, 3D LUT & Film Grain` (`MLXColorGradeLUT`)
- Commercial finishing node for both still images and full video frame batches.
- Includes 6 built-in film look presets (`Commercial Clean Punch`, `Teal & Orange Cinema`, `Warm Golden Hour`, `Cool Luxury Tech`, `Kodak 2383 Warm Film`, `Matte Editorial Desat`) plus trilinear **Adobe `.cube` 3D LUT** support (place `.cube` files in `models/luts/`).
- Full grading controls: exposure (EV), contrast, saturation, color temperature, tint, shadow lift, highlight gain, vignette, and deterministic midtone-weighted per-frame film grain.

### 6. `Meme Caption & White Bar` (`MLXMemeCaption`)
- Adds **White Header Bar** captions (Reels / TikTok / X style, even-height safe for H.264) or **Classic Impact (Top + Bottom)** outlined captions across images or full video batches.

### 7. `Burn Timed Subtitles (SRT)` (`MLXBurnSubtitles`)
- Burns time-synced `.srt` captions (directly wired from `MLXTranscribe.srt`) onto video frames in **Viral Bold Pop (Yellow)**, **Clean White Outline**, or **Boxed Caption Bar** styles.

### 8. `Meme Video FX` (`MLXMemeFX`)
- Comedic social/meme effects for images and videos: **Dramatic Zoom-In**, **Freeze-Frame B&W (Record Scratch)**, **Deep-Fry (Crispy Meme)**, and **VHS / Retro CRT Glitch**.

## Best-Practice Settings by Model

| Model | Best For | Steps (`0` = auto) | Guidance (`0` = auto) | Quantize | Notes |
| --- | --- | --- | --- | --- | --- |
| **Qwen-Image 2.1 Turbo** | T2I, text rendering, multi-ref edits, relighting, RGBA cutouts | `8` | `1.0` | `8-bit` | Use `>= 1024px` (multiple of 32). |
| **Z-Image Turbo** | Ultra-fast photorealistic T2I | `9` | `0.0` (none) | `8-bit` or `none` | Fast 9-step schedule, Apache 2.0. |
| **FLUX.2 Klein 4B** | Instant 4-step T2I & fast edits | `4` | `1.0` | `8-bit` or `none` | Smallest & fastest 4-step model. |
| **SeedVR2 3B / 7B** | 1-step diffusion upscaling & restoration | `1` (built-in) | — | `none (fp16)` | Use `softness = 0.3–0.5` on portraits; `0.0` for max sharpness. |

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision.git
pip install --no-deps mflux piexif
```

Example workflows are included in `example_workflows/`.

## Credits

- [`filipstrand/mflux`](https://github.com/filipstrand/mflux) — MLX image generation, editing, and upscaling backend
- [`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Apache-2.0) — PBR LoRA weights, Marigold v2 VAEs, and conditioning embeddings
