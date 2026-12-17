# Vin-Musicator

Local Streamlit UI and REST API for generating music with YuE2 and organizing tracks, albums, and playlists. Everything (`.venv`, weights, caches, outputs) stays inside this folder.

## Setup & Run

```bash
./install.sh
./run_studio.sh
```

`install.sh` creates a Python 3.12 `.venv` via `uv` and installs base requirements (`requirements.txt`). On first launch, open **Setup & System** in the UI to pick your hardware (Apple Silicon MLX, NVIDIA CUDA, Intel XPU, or CPU)—it installs the runtime and downloads the model weights.

## Modes

- **Draft** (8 steps, ~8 min for a 3:48 track on a 16 GB M4 Air)
- **Studio** (32 steps, ~22 min)

Any draft can be upgraded later with **Upgrade to Studio** (~17 min), keeping the same composition and original draft.

On Apple Silicon, `mlx-whisper` automatically times lyrics for synced playback in **Now Playing**.

## HTTP API

`./run_studio.sh` starts the API alongside the UI at `http://127.0.0.1:8502` (override with `VIN_API_HOST` / `VIN_API_PORT`, or set `VIN_API_DISABLE=1`).

Run standalone:

```bash
.venv/bin/python -m studio.api --host 127.0.0.1 --port 8502
```

Quick examples:

```bash
# Queue a song (POST /api/songs/bulk also accepts {"songs": [...]})
curl -X POST http://127.0.0.1:8502/api/songs \
  -H "Content-Type: application/json" \
  -d '{"title": "Neon Skyline", "style": "synthwave, analog bass, 110 BPM, instrumental", "instrumental": true, "mode": "draft"}'

# Check queue
curl http://127.0.0.1:8502/api/queue

# Download finished track (flac | mp3 | wav)
curl -L "http://127.0.0.1:8502/api/songs/<song_id>/audio?format=mp3" -o song.mp3
```
