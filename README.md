# Local AI Clone Intro Video Pipeline

A **100% local**, open-weights, multi-GPU (**Podman** + **`uv`**) pipeline for cloning your voice, animating your portrait into a talking half-body avatar, and generating video presentations directly from text—with zero cloud API keys and zero audio/video leaving your machine.

## Architecture

1. **Stage 1 — Local Voice Cloning (`VoxCPM2`, Apache 2.0)**
   - Clones your voice locally from a 10–30 second reference clip (~8 GB VRAM, 48 kHz studio WAV output).
   - Supports **Ultimate Cloning** (reference audio + exact transcript for maximum vocal fidelity) and **Controllable Voice Cloning** (natural-language delivery/style prompts layered onto your cloned voice).
   - Automatically unloads the TTS model and clears GPU memory before Stage 2.
2. **Stage 2 — Talking-Body Avatar Synthesis (`EchoMimicV3`, Apache 2.0)**
   - Animates your uploaded reference photo directly into a full-screen, half-body presentation with natural hand and upper-body gestures.
   - Supports **EchoMimicV3-Flash** (fast 8-step preview, 12 GB+ VRAM, automatic audio chunking + frame continuity for 15–60s clips) and **EchoMimicV3-preview** (15–25 step high-quality half-body generation with sliding-window crossfade and TensorFlow-free OpenCV face detection).
3. **Interfaces**
   - **Digital Twin Studio (Gradio Web UI)** on port `7860`: manage reusable local voice & avatar profiles, preview/iterate on cloned audio in seconds, render video from your preview take or run 1-click full generation, and browse render history.
   - **Headless CLI** (`digital-twin-cli` / `python -m digital_twin.pipeline`): runs the same core pipeline for batch or scripted generation.

Both dev containers preinstall `ffmpeg`, `uv`, `ruff`, `pytest`, and the Google Antigravity CLI (`agy`).

## Hardware Requirements

| Component | Requirement |
| --- | --- |
| **NVIDIA GPU** | 12 GB VRAM min (EchoMimicV3-Flash), 24 GB+ recommended (EchoMimicV3-preview), CUDA >= 12.1 |
| **AMD GPU (Experimental)** | 16–24 GB VRAM (RDNA3 / `gfx1100` tested with ROCm 6.4+ & PyTorch 2.6) |
| **System RAM** | 16 GB min / 32 GB recommended |
| **CPU Instructions** | x86_64 with AVX2 & FMA |
| **Disk Space** | ~40–60 GB free SSD (for VoxCPM2 + Wan2.1 + EchoMimicV3 checkpoints) |

## Quick Start

### 1. Configure VS Code Dev Containers for Podman

Install Podman (plus NVIDIA Container Toolkit / CDI for NVIDIA GPUs, or ROCm drivers for AMD GPUs), then set the container runtime in your VS Code `settings.json`:

```json
{
  "dev.containers.dockerPath": "podman"
}
```

> **Zed users:** enable `"use_podman": true` in your Zed `settings.json`.

### 2. Open the Dev Container

1. Open this repository in VS Code (or Zed).
2. Run **Dev Containers: Reopen in Container** and choose your GPU profile:
   - `AI Clone (NVIDIA CUDA + Podman + uv)`
   - `AI Clone (AMD ROCm + Podman + uv)`
3. Port `7860` is automatically forwarded to your host browser.

### 3. Download Models & EchoMimicV3

Run the bootstrap script inside the dev container terminal to clone `antgroup/echomimic_v3` into `third_party/echomimic_v3` and download Hugging Face checkpoints into `models/`:

```bash
# Fast setup (VoxCPM2 + EchoMimicV3-Flash)
python scripts/setup_models.py --mode flash

# Or download both Flash and High-Quality Preview weights
python scripts/setup_models.py --mode all
```

### 4. Launch the Local Web UI (Digital Twin Studio)

```bash
digital-twin-ui
# Or: python -m digital_twin.ui --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860` in your host browser:

1. Go to the **Profiles** tab to save your **Voice Profile** (upload or record a clean 10–30s sample + exact transcript) and **Avatar Profile** (well-lit half-body portrait photo).
2. Go to the **Studio** tab, pick your profiles, paste your 15–60s presentation script, and click **1. Preview Cloned Audio (Fast)** to verify tone and pacing.
3. Click **2. Render Video from Preview Audio** (or **One-Click: Generate Full Video**).
4. Review past renders anytime in the **History** tab (stored under `outputs/<timestamp>_<label>/`).

### 5. Headless CLI Usage

```bash
# Full presentation render (Flash mode)
digital-twin-cli \
  --voice my-studio-voice \
  --avatar half-body-office-photo \
  --text "Hi everyone! Welcome to our completely local digital twin pipeline." \
  --style "warm, confident presenter tone" \
  --mode flash

# Fast audio-only preview
digital-twin-cli \
  --voice my-studio-voice \
  --script-file intro.txt \
  --audio-only
```

## Development & Roadmap

- Run linting, unit tests, and container/GPU smoke verification inside the dev container:

  ```bash
  ruff check src scripts tests
  pytest
  python scripts/smoke_test.py
  ```

- See the repository's **GitHub Issues** for the prioritized improvement backlog and roadmap.

## License

This project is licensed under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE) license. Upstream model weights (`openbmb/VoxCPM2`, `alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP`, `BadToBest/EchoMimicV3`) are licensed under Apache 2.0.
