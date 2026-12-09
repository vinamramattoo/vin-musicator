# Vin-Musicator

Local Streamlit UI for generating songs, playlists, and albums with YuE2. Everything—the virtual environment, Hugging Face cache, model weights, and generated audio—stays inside this folder.

## Features

- **Create**
  - Generate 48 kHz stereo tracks from a style description and lyrics, or switch on **Instrumental** for vocal-free music.
  - **Plan Score** lets you generate and edit the ABC notation before rendering audio.
  - Supports `full`, `melody`, and `off` CoT modes, custom seeds, CFG scale, token limits, ODE step count (`32` / `16` / `8`), and `8bit` / `bf16` / `4bit` precision on Apple Silicon MLX.
  - Live progress bar with stage status, token count, and tokens/sec.
  - Draft inputs persist automatically across browser reloads.
- **Albums & Playlists**
  - Batch-generate multi-track albums under a shared base style or build themed playlists from a track queue.
  - Manage existing albums and playlists, play tracks, or remove items.
- **Library**
  - Search by title, style, or lyrics and filter by favorites.
  - Play tracks in the sidebar mini-player, inspect lyrics and ABC scores, remix any track (`cot="melody"`), or export to FLAC, MP3, and WAV.
- **Setup & System**
  - Select your hardware profile (**Apple Silicon MLX**, **NVIDIA CUDA**, **Intel XPU**, or **CPU / x86_64**) to install only the optimized packages and weights for your machine and remove unused ones.
  - Check runtime status, local paths, and unload the cached model from memory.

## Setup & Run

```bash
./run_studio.sh
```
