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

## Draft and Studio

Pick a **Mode** on the Create page:

| Mode | 3:48 song on a 16 GB M4 MacBook Air |
|---|---|
| Draft | ~8 min |
| Studio | ~22 min |

A draft can be upgraded later with **Upgrade to Studio** (song ⋯ menu, Latest creation card, or Now Playing). It keeps the same composition and only redoes the audio, ~17 min. The draft is kept for comparison. Library has a **Drafts** filter.

## Queue

**Create song** and **Upgrade to Studio** add to a queue instead of blocking the app. Tasks run one at a time in a separate worker process (`studio/worker.py`).

- **Queue** page: the running song with progress and **Cancel**, waiting songs with reorder and remove, and finished songs with **Play** or **Retry**.
- The Create page shows an **In progress** list, and other pages show a live status card in the sidebar. A message pops up when each song is ready.
- The queue is saved in `library/jobs.json`, so it survives page reloads. The worker keeps going if you close the browser or stop Streamlit, and exits on its own when the queue is empty (freeing all model memory). If the worker crashes, the song is marked failed and can be retried.

## Lyrics sync

After a song is created, the queue times its lyrics so Now Playing lights up the
line being sung and scrolls along. Songs made before this get a **Sync lyrics**
button on Now Playing.

- A small Whisper model (`mlx-community/whisper-large-v3-turbo-q4`, ~460 MB,
  downloaded on first use) listens for rough word timestamps; those words are
  matched in order against your written lyrics, so a perfect transcript isn't needed.
- Section tags (`[Chorus]`) and lines in parentheses aren't timed.
- If too few words match, the lyrics stay plain.
- Runs as a short task in the queue. Apple Silicon only (`mlx-whisper`, installed without PyTorch).

## Apple Silicon optimizations (`studio/mlx_fast.py`)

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

Synthesis runs at about 95% of the M4 GPU's measured compute limit. A fanless MacBook Air also slows down ~20% under sustained load.

The NVIDIA/PyTorch backend uses the upstream `offload_ar` option for low-VRAM mode.
