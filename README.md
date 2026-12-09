# Vin-Musicator

Local Streamlit UI for generating songs and organizing them into playlists and albums with YuE2. Everything—the virtual environment, Hugging Face cache, model weights, and generated audio—stays inside this folder.

## Features

- **Create**
  - Generate 48 kHz stereo tracks individually from a style description and lyrics, or switch on **Instrumental** for vocal-free music.
  - **Plan Score** lets you generate and edit the ABC notation before rendering audio.
  - Supports `full`, `melody`, and `off` CoT modes, custom seeds, CFG scale, token limits, ODE step count (`32` / `16` / `8`), and `8bit` / `bf16` / `4bit` precision on Apple Silicon MLX.
  - Add newly generated tracks directly to any album or playlist.
  - Draft inputs persist automatically across browser reloads.
- **Library**
  - Search by title, style, or lyrics and filter by favorites.
  - Play tracks in the sidebar mini-player, inspect lyrics and ABC scores, remix any track (`cot="melody"`), add to any album or playlist, or export to FLAC, MP3, and WAV.
- **Albums & Playlists**
  - Create albums and playlists and add/remove tracks from your Library.
- **Setup & System**
  - Select your hardware profile (**Apple Silicon MLX**, **NVIDIA CUDA**, **Intel XPU**, or **CPU / x86_64**) to install only the optimized packages and weights for your machine and remove unused ones.

## Setup & Run

```bash
./run_studio.sh
```
