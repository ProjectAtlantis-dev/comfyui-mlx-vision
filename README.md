# ComfyUI-MLX-Vision

Unified Apple Silicon (Metal / MLX — **M1, M2, M3, M4, M5**) visual studio node pack for ComfyUI — combining original image/video/2D-game finishing nodes with [`mflux`](https://github.com/filipstrand/mflux), [`mlx-vlm`](https://github.com/Blaizzy/mlx-vlm), and [`vtracer`](https://github.com/visioncortex/vtracer), managed by a shared MLX cache so switching between models frees unified Metal RAM automatically.

## Apple Silicon Hardware & Unified RAM Guide

Runs on any **Apple Silicon Mac (M1–M5)** with macOS Metal:

| Unified RAM Tier | What Runs Smoothly |
| --- | --- |
| **16 GB** | All pure finishing/2D-game nodes (Color Grade/LUT, Meme Caption/FX, Subtitles, Sprite Sheets, Icons, SVG, Auto-Tileset, Multi-Shot Assembler), `FLUX.2 Klein 4B` (`8-bit`/`4-bit`), `Z-Image Turbo` (`4-bit`), `Qwen3-VL-4B` / `8B-4bit`, and `SeedVR2 3B`. |
| **24 GB – 32 GB** | Everything above plus `Qwen-Image 2.1 Turbo` (`4-bit`/`8-bit`), `Z-Image Turbo` (`8-bit`), `FLUX.2 Klein 9B` (`4-bit`), and `SeedVR2 7B`. |
| **48 GB – 128+ GB** | Everything at full `8-bit` / `bf16` resolution without swapping, including multi-stage chains (e.g., `Qwen-Image 2.1` → `SeedVR2 7B` → `Qwen3-VL-8B`). |

## Nodes (`image/mlx`)

### MLX Model Nodes (wrapping `mflux` & `mlx-vlm`)
1. **`MLX Image Generate` (`MLXImageGenerate`)** — **Qwen-Image 2.1 Turbo** (8 steps, crisp text & photorealism), **Z-Image Turbo** (9 steps, Apache-2.0), **FLUX.2 Klein 4B / 9B** (4 steps), and **FLUX.3 Klein**.
2. **`MLX Image Edit` (`MLXImageEdit`)** — **Qwen-Image 2.1 Turbo Edit** (8 steps, multi-ref compositing up to 3 images, relighting, mask inpainting, prefix KV caching, native **RGBA** output) plus **FLUX.2/3 Klein Edit**.
3. **`MLX Upscale (SeedVR2 3B / 7B)` (`MLXSeedVR2Upscale`)** — 1-step diffusion super-resolution (`2x/3x/4x` or target short side `1080/1440/2160`) with `softness` control (`0.3–0.5` for natural portraits).
4. **`MLX Vision-Language Prompt & Caption (Qwen3-VL)` (`MLXVLMAnalyze`)** — Local Apple Silicon **Qwen3-VL / Qwen2.5-VL** (`mlx-vlm`) on images or sampled video frames for auto-prompting LTX-2.3, MOSS/Foley SFX, Qwen edits, game asset JSON metadata, or LoRA captions — zero external APIs.

### Original Studio Finishing, Social/Meme & 2D Game Nodes (100% Project Atlantis Code)
5. **`Color Grade, 3D LUT & Film Grain` (`MLXColorGradeLUT`)** — 6 built-in film looks, Adobe `.cube` 3D LUT trilinear interpolation (`models/luts/`), EV/contrast/saturation/temp/tint/vignette, and deterministic per-frame film grain.
6. **`Meme Caption & White Bar` (`MLXMemeCaption`)** — White header bar (Reels/TikTok/X, H.264 even-height safe) or Classic Impact top+bottom outlined captions across stills or video batches.
7. **`Burn Timed Subtitles (SRT)` (`MLXBurnSubtitles`)** — Burns `.srt` captions (directly from `MLXTranscribe.srt`) onto video in Viral Bold Pop, Clean White Outline, or Boxed Bar styles.
8. **`Meme Video FX` (`MLXMemeFX`)** — Dramatic Zoom-In, Freeze-Frame B&W (Record Scratch), Deep-Fry, and VHS/CRT Glitch.
9. **`Game Sprite Sheet & VFX Flipbook Packer` (`MLXSpriteSheetAndFlipbook`)** — Pivot-aligned RGBA sprite sheets (`Bottom Center` / `Center`) with auto or luma keying + Godot/Unity/Phaser `.json` atlas export.
10. **`Game UI / Inventory Icon Packer (RGBA)` (`MLXGameIconPacker`)** — Auto-keys, trims, centers, adds dark UI outlines & drop shadows, and exports power-of-two (`64–512px`) RGBA icons.
11. **`Image to Scalable Vector SVG (vtracer)` (`MLXImageToSVG`)** — Local raster-to-vector `.svg` logo/icon tracer powered by `visioncortex/vtracer`.
12. **`2D Auto-Tile / Wang & 47-Tile Blob Tileset Builder` (`MLXAutoTileBuilder`)** — Complete **47-Tile Blob (8×6)** or **16-Tile Cardinal Wang (4×4)** tilesets with bitmask `.json` lookup tables for Godot `TileMapLayer`, Unity `RuleTile`, and Tiled.
13. **`Multi-Shot Commercial & Trailer Video Assembler` (`MLXMultiShotAssembler`)** — Stitches 1–6 clips/stills into one aspect-matched timeline with Hard Cut, Crossfade, Dip to Black/White, or Wipe Left transitions.

> Looking for **MLX Comfy Tatami PBR (5 Maps)** and 3D worldbuilding tools? That node moved into [`ProjectAtlantis-dev/comfyui-atlantis-worldbuilding`](https://github.com/ProjectAtlantis-dev/comfyui-atlantis-worldbuilding) with the exact same `MLXComfyTatamiPBR` node ID (zero workflow breakage).

## Included Workflows (`example_workflows/`)

| Workflow | Pipeline | Prerequisite Packs / Deps | Min Unified RAM | Model License / Commercial Use |
| --- | --- | --- | --- | --- |
| `MLX_Image_Generate.json` | Text → `MLXImageGenerate` (Qwen-Image 2.1 / Z-Image / FLUX.2 Klein) | None (this pack + ComfyUI built-ins) | **16 GB** (`4-bit` / Klein 4B) / **32 GB** (`8-bit` Qwen) | Apache-2.0 (Qwen / Z-Image / FLUX.2 Klein 4B); check BFL license for Klein 9B/FLUX.3 |
| `MLX_Image_Edit.json` | Image(s) + instruction → `MLXImageEdit` (RGBA cutout / multi-ref edit) | None (this pack + ComfyUI built-ins) | **24 GB** (`4-bit`) / **32 GB** (`8-bit`) | Apache-2.0 (Qwen-Image 2.1 Edit) |
| `MLX_Upscale_SeedVR2_Image.json` | Image → `MLXSeedVR2Upscale` (SeedVR2 3B/7B 1-step restoration) | None (this pack + ComfyUI built-ins) | **16 GB** (3B) / **32 GB** (7B) | Apache-2.0 (SeedVR2) |
| `MLX_VLM_AutoPrompt_Image_and_Video.json` | Image/video → `MLXVLMAnalyze` (`Qwen3-VL-8B-Instruct-4bit`) → prompt / JSON | None (this pack + `mlx-vlm`) | **16 GB** (`4-bit`) / **24 GB** (`8-bit`) | Apache-2.0 (Qwen3-VL) |
| `MLX_ColorGrade_LUT.json` | Image/video → `MLXColorGradeLUT` (film looks, `.cube` 3D LUT, grain) | None (this pack + ComfyUI built-ins) | **8 GB** | MIT (Original Project Atlantis code) |
| `Game_2D_Vector_SVG_and_AutoTileset.json` | Logo/tile → `MLXImageToSVG` (`.svg`) + `MLXAutoTileBuilder` (47-tile Blob) | None (this pack + `vtracer`) | **8 GB** | MIT (`vtracer` + original code) |
| `Game_2D_VFX_Flipbook_SpriteSheet_and_Icons.json` | Frames/icons → `MLXSpriteSheetAndFlipbook` + `MLXGameIconPacker` | None (this pack + ComfyUI built-ins) | **8 GB** | MIT (Original Project Atlantis code) |
| `Commercial_MultiShot_Trailer_Assembly.json` | 1–6 clips/stills → `MLXMultiShotAssembler` + `MLXColorGradeLUT` → `.mp4` | None (this pack + ComfyUI built-ins) | **16 GB** | MIT (Original Project Atlantis code) |
| `Meme_WhiteBar_and_Impact_Caption.json` | Image/video → `MLXMemeCaption` (white bar / classic Impact) | None (this pack + ComfyUI built-ins) | **8 GB** | MIT (Original Project Atlantis code) |
| `Meme_Viral_BurnedIn_Captions.json` | Video → `MLXTranscribe` (`.srt`) → `MLXBurnSubtitles` → `.mp4` | [`comfyui-mlx-audio`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-audio) (`MLXTranscribe`) | **16 GB** | MIT (Whisper + original code) |
| `Meme_Comedic_FX_Freeze_Zoom_BassBoost.json` | Video → `MLXMemeFX` + `MLXAudioFX` → `.mp4` | [`comfyui-mlx-audio`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-audio) (`MLXAudioFX`) | **8 GB** | MIT (Original Project Atlantis code) |

## Best-Practice Settings by Model

| Model | Best For | Steps (`0` = auto) | Guidance (`0` = auto) | Quantize | Min RAM | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen-Image 2.1 Turbo** | T2I, text rendering, multi-ref edits, relighting, RGBA cutouts | `8` | `1.0` | `8-bit` (`4-bit` low RAM) | **24–32 GB** | Use `>= 1024px` (multiple of 32). |
| **Z-Image Turbo** | Ultra-fast photorealistic T2I | `9` | `0.0` (none) | `8-bit` or `4-bit` | **16–24 GB** | Fast 9-step schedule, Apache-2.0. |
| **FLUX.2 Klein 4B** | Instant 4-step T2I & fast edits | `4` | `1.0` | `8-bit` or `none` | **16 GB** | Smallest & fastest 4-step model. |
| **SeedVR2 3B / 7B** | 1-step diffusion upscaling & restoration | `1` (built-in) | — | `none (fp16)` | **16 GB** (3B) / **32 GB** (7B) | Use `softness = 0.3–0.5` on portraits; `0.0` for max sharpness. |
| **Qwen3-VL-8B-Instruct** | Auto-prompting, video captioning, game asset JSON tagging | — | — | `4-bit` / `8-bit` | **16 GB** (`4-bit`) / **24 GB** (`8-bit`) | Runs via `mlx-vlm` with zero external APIs. |

## What We Built vs. Upstream Backends

- **Original Project Atlantis Code (MIT):** Shared MLX cross-node Metal cache eviction (`unload_after` + automatic unload on model switch), `MLXColorGradeLUT` (3D `.cube` trilinear LUT + film presets + grain), `MLXMemeCaption`, `MLXBurnSubtitles`, `MLXMemeFX`, `MLXSpriteSheetAndFlipbook`, `MLXGameIconPacker`, `MLXAutoTileBuilder` (16-tile Wang & 47-tile Blob bitmask generator), `MLXMultiShotAssembler`, and ComfyUI V3 wrappers for `mflux`, `mlx-vlm`, and `vtracer`.
- **Upstream Engines & Weights:**
  - [`filipstrand/mflux`](https://github.com/filipstrand/mflux) (MIT) — MLX diffusion/edit/SeedVR2 backend
  - [`Blaizzy/mlx-vlm`](https://github.com/Blaizzy/mlx-vlm) (MIT) — Apple Silicon MLX vision-language inference backend
  - [`visioncortex/vtracer`](https://github.com/visioncortex/vtracer) (MIT) — Native raster-to-vector `.svg` tracing engine

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision.git
pip install --no-deps mflux mlx-vlm piexif
pip install vtracer
```
