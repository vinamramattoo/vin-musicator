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
