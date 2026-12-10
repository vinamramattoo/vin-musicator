# Vin-Musicator

Local Streamlit UI for generating music with YuE2 and managing songs, albums, and playlists. The `.venv`, model weights, caches, and outputs all stay inside this directory.

## What's in the UI

- **Create**: Generate songs from a style prompt and lyrics (or toggle Instrumental). Shows the last generated track with direct Add to Album / Playlist and FLAC/MP3/WAV export.
- **Library**: Searchable compact tracklist with favorites, remixing, lyrics, downloads, and album/playlist assignment.
- **Albums & Playlists**: Create albums or playlists and add tracks from your library.
- **Now Playing**: Persistent bottom player bar (keeps playing across page switches with auto-next) plus a full lyrics and queue view.
- **Setup & System**: Pick your hardware profile (Apple Silicon MLX, NVIDIA CUDA, Intel XPU, or CPU) to install only the dependencies and weights needed for your machine.

## Run

```bash
./run_studio.sh
```

## Quality and speed

Pick a **Quality** on the Create page:

| Quality | Acoustic steps | 3:48 song on a 16 GB M4 MacBook Air |
|---|---|---|
| Studio | 32 | ~22 min |
| Balanced | 16 | ~13 min |
| Fast draft | 8 | ~8 min |

**Draft first, upgrade later.** Try ideas as Fast drafts. When one is a keeper, click **Upgrade to Studio quality** (on the song's ⋯ menu, the Latest creation card, or Now Playing). The upgrade reuses the saved composition, seed and noise, so the melody, vocals and arrangement stay exactly the same; it only redoes the acoustic synthesis at 32 steps and skips the ~4 minutes of composing. The draft is kept as `audio-draft.flac`, and Now Playing lets you compare the two. Use the **Drafts** filter in Library to find songs that can still be upgraded.

### Background queue

**Create song** and **Upgrade to Studio** add a task to a queue instead of blocking the app, so you can keep writing new songs, browsing and listening while it works. Tasks run one at a time in a separate worker process (`studio/worker.py`).

- **Queue** page: the running task with live progress and **Cancel**, the waiting list with move-to-front / up / down / remove, time estimates (learned from this Mac's recent runs), and recently finished tasks with **Play** or **Retry**.
- The Create page shows an **In progress** list, and other pages show a live status card in the sidebar. A message pops up when each song is ready.
- The queue is saved in `library/jobs.json`, so it survives page reloads. The worker keeps going if you close the browser or stop Streamlit, and exits on its own when the queue is empty (freeing all model memory). If the worker crashes, the task is marked failed and can be retried.

### Apple Silicon optimizations (`studio/mlx_fast.py`)

Measured by replaying a saved 3:48 song (same seed) on an M4 MacBook Air, 16 GB. Tokens and latents are bit-identical to the original run.

| Stage | Before | After |
|---|---|---|
| Composing (ABC score) | 33 s | 31 s |
| Music tokens | 180 s (31.7 tok/s) | 144 s (39.7 tok/s) |
| Acoustic synthesis, 32 steps | 1499 s | 1117 s |
| Audio decode | 31 s | 28 s |
| **Total** | **29.1 min** | **22.1 min** |

- **Pipelined token decoding:** the next token's GPU work is queued before the CPU reads the current one, so the GPU never sits idle between tokens.
- **Lower memory during synthesis:** the conditioning model's 28 layers are freed as soon as the song's prefix is encoded (GPU memory 7.6 GB → 3.6 GB), which stops swapping on 16 GB Macs.
- Each stage's model is freed before the next one loads.

Synthesis itself runs at about 95% of the M4 GPU's measured compute limit, so the remaining big speedups come from using fewer steps (the Quality picker). A fanless MacBook Air also slows down ~20% under sustained load.

The NVIDIA/PyTorch backend uses the upstream `offload_ar` option for low-VRAM mode, and the Quality picker and upgrade flow work on every backend.
