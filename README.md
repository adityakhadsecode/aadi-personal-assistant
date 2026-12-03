# Aadi

A voice assistant for this Windows laptop: Rust real-time audio core (`aadi-core`) + Python sidecar (`aadi-brain`) with Hermes Agent, Groq, Parakeet STT and Phonon TTS. Plans and status: [docs/](docs/).

## Setup

1. Copy `.env.example` to `.env` and set `GROQ_API_KEY` (https://console.groq.com/keys).
2. Python side (needs [uv](https://docs.astral.sh/uv/)):
   ```powershell
   cd python
   uv sync
   uv run aadi-brain doctor --ping
   uv run aadi-brain chat
   ```
3. Aadi's Hermes Agent (tools, memory, skills) lives at `%LOCALAPPDATA%\aadi\hermes`. Talk to it with:
   ```powershell
   uv run aadi-brain chat --agent hermes
   ```
   Set `[agent] backend = "hermes"` in `config.toml` to make it the default. When Aadi wants to run a dangerous command (delete, kill, registry, ...) it stops and asks `allow? [y/N]`.
   To change Aadi's Hermes settings, use `hermes config set ...` (the user env var `HERMES_HOME` points at Aadi's folder).
4. Local speech (models download on first use, ~1 GB):
   ```powershell
   uv run aadi-brain say "Hello, I'm Aadi."      # Phonon TTS, plays through the default speaker
   uv run aadi-brain voices                      # pick a voice for [speech.tts].voice
   uv run aadi-brain hear recording.wav          # Parakeet STT
   uv run aadi-brain speech-bench                # TTS -> STT round trip with timings
   ```
5. Rust side:
   ```powershell
   cd rust
   cargo run -- devices
   cargo run -- meter --seconds 5
   cargo run -- beep --flush-after-ms 300
   ```

Settings live in `config.toml` (shared by both halves). Keys stay in `.env`.

## Tests

```powershell
cd python; uv run pytest            # fast tests
cd python; uv run pytest -m slow    # also loads the real speech models
cd rust; cargo test
```
