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

### 4. `Color Grade, 3D LUT & Film Grain` (`MLXColorGradeLUT`)
- Commercial finishing node for both still images and full video frame batches.
- Includes 6 built-in film look presets (`Commercial Clean Punch`, `Teal & Orange Cinema`, `Warm Golden Hour`, `Cool Luxury Tech`, `Kodak 2383 Warm Film`, `Matte Editorial Desat`) plus trilinear **Adobe `.cube` 3D LUT** support (place `.cube` files in `models/luts/`).
- Full grading controls: exposure (EV), contrast, saturation, color temperature, tint, shadow lift, highlight gain, vignette, and deterministic midtone-weighted per-frame film grain.

### 5. `Meme Caption & White Bar` (`MLXMemeCaption`)
- Adds **White Header Bar** captions (Reels / TikTok / X style, even-height safe for H.264) or **Classic Impact (Top + Bottom)** outlined captions across images or full video batches.

### 6. `Burn Timed Subtitles (SRT)` (`MLXBurnSubtitles`)
- Burns time-synced `.srt` captions (directly wired from `MLXTranscribe.srt`) onto video frames in **Viral Bold Pop (Yellow)**, **Clean White Outline**, or **Boxed Caption Bar** styles.

### 7. `Meme Video FX` (`MLXMemeFX`)
- Comedic social/meme effects for images and videos: **Dramatic Zoom-In**, **Freeze-Frame B&W (Record Scratch)**, **Deep-Fry (Crispy Meme)**, and **VHS / Retro CRT Glitch**.

### 8. `Game Sprite Sheet & VFX Flipbook Packer` (`MLXSpriteSheetAndFlipbook`)
- Packs animation frame batches into pivot-aligned RGBA sprite sheets (`Bottom Center` for zero-jitter characters, `Center` for VFX explosions/spells) with auto background keying or luma-keying for fire/magic VFX, and exports PNG + Godot/Unity/Phaser atlas `.json`.

### 9. `Game UI / Inventory Icon Packer (RGBA)` (`MLXGameIconPacker`)
- Auto-keys, trims, centers, adds optional crisp dark UI outlines & drop shadows, and exports power-of-two (`64/128/256/512px`) transparent RGBA game icons.

> Looking for **MLX Comfy Tatami PBR (5 Maps)** and 3D worldbuilding tools? That node moved into [`ProjectAtlantis-dev/comfyui-atlantis-worldbuilding`](https://github.com/ProjectAtlantis-dev/comfyui-atlantis-worldbuilding) with the exact same `MLXComfyTatamiPBR` node ID (zero workflow breakage) plus seamless tiling, ORM packing, 360° HDRI skyboxes, and 3D terrain export.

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
