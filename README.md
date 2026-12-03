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
5. Rust side (the real-time audio core):
   ```powershell
   cd rust
   cargo build --release
   cargo run --release -- devices
   cargo run --release -- meter --seconds 5
   cargo run --release -- beep --flush-after-ms 300
   ```
6. Talk to Aadi (starts `aadi-core` for the mic and speakers, downloads the Silero VAD model on first run):
   ```powershell
   cd python
   uv run aadi-brain voice                 # [agent].backend; --agent hermes for tools
   ```
   Use a headset for now: on open laptop speakers Aadi can hear itself and cut itself off. If you have to use speakers, set `[vad] barge_in = false` (Aadi then can't be interrupted by voice).
   Talk over Aadi to interrupt it; it remembers only what you heard. When Hermes wants to run a dangerous command, Aadi asks out loud and only a clear "yes" allows it.

Settings live in `config.toml` (shared by both halves). Keys stay in `.env`.

## Tests

```powershell
cd python; uv run pytest            # fast tests
cd python; uv run pytest -m slow    # also loads the real speech models
cd rust; cargo test
```

Scripted voice test without a mic or speakers (a fake mic plays WAV files, the speaker output is recorded):
```powershell
cd python
uv run aadi-brain voice --turns 1 "--core-arg=--mic-script=1.0:question.wav" --core-arg=--null-output "--core-arg=--record-output=reply.wav" --core-arg=--once
```
