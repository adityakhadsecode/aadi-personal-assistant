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
   uv run aadi-brain voice                 # [agent].backend; --agent hermes for Hermes
   ```
   How Aadi listens is `[activation] mode` in `config.toml` (or switch it live from the tray icon's menu):
   - `push_to_talk` (default): hold **Ctrl+Alt+A** while you speak, or tap it and speak. A rising tone means the mic is open.
   - `always_on`: always listening; **Ctrl+Alt+M** mutes and unmutes.
   - `wake_word`: always listening, but Aadi only answers when you name it: "Hey Aadi, what's my battery level?" or "What time is it, Aadi?". "Hey Aadi" alone opens the mic for your request.

   A **Liquid Glass Dynamic Notch** hangs at the top-center of your screen (`[ui] notch = true`, `[ui] glass = "refract" | "frosted"`), showing live mic waves, active tools, spoken captions, an audio-reactive orb, clickable **Allow / Deny** approval cards, and hover buttons for **Talk**, **Stop**, **Mute**, and **Settings** (opens a dark-Mica Settings window that edits `config.toml` and `.env`). The tray icon mirrors the same state and menu.
   WebRTC AEC3 echo cancellation (`[audio] aec = true`) is built into `aadi-core` so open laptop speakers work with barge-in (and it automatically steps aside when headphones/earbuds are active). `aadi-brain qa echo --speaker Speakers` measures your speaker-to-mic path, and the transcript echo guard drops any residual tail echo instead of answering it.
   Talk over Aadi (or press the talk key) to interrupt it; it remembers only what you heard.
7. What Aadi can do on the laptop (`[tools] enabled`): speaker volume, media keys, open apps, websites (including in a chosen browser like Edge or Chrome), folders and settings pages, play songs/videos directly on YouTube (`play_youtube`), switch/minimize/maximize/close windows, read or write the clipboard, look things up on Wikipedia (or open a browser search), battery and brightness, lock, sleep, restart and shut down. Sleep, restart and shut down ask first, and only a clear "yes" goes ahead; the same goes for commands Hermes flags as dangerous. Try a tool by hand:
   ```powershell
   uv run aadi-brain tool                                   # list the tools
   uv run aadi-brain tool system '{"action": "battery"}'
   ```
   With the Hermes backend, add `"aadi"` to `[agent].toolsets` to give Hermes these tools (about 1K more tokens per request).

Settings live in `config.toml` (shared by both halves). Keys stay in `.env`.

## Tests

```powershell
cd python; uv run pytest            # fast tests
cd python; uv run pytest -m slow    # also loads the real speech models
cd python; uv run pytest -m live    # real Groq, Hermes and aadi-core (~3 min, uses API tokens)
cd rust; cargo test
```

End-to-end QA (needs `cargo build --release` in `rust/`):
```powershell
cd python
uv run aadi-brain qa run --list          # scripted conversations: answer, follow_up, barge_in, push_to_talk, wake_word, tool
uv run aadi-brain qa run                 # all of them; a second voice plays the user, nothing comes out of the speakers
uv run aadi-brain qa run barge_in --agent hermes
uv run aadi-brain qa echo --speaker Speakers   # plays ~15 s of Aadi on that speaker and measures the echo in the mic
uv run aadi-brain qa report              # latency and wake word summary of your real voice sessions
```
`aadi-brain voice` logs timings (never what was said) to `logs/voice-metrics.jsonl`; `qa report` summarizes them.

Scripted voice test without a mic or speakers (a fake mic plays WAV files, the speaker output is recorded):
```powershell
cd python
uv run aadi-brain voice --turns 1 "--core-arg=--mic-script=1.0:question.wav" --core-arg=--null-output "--core-arg=--record-output=reply.wav" --core-arg=--once
# push to talk with a scripted key: held from 0.8 s to 3.4 s; --headless skips the tray and hotkeys
uv run aadi-brain voice --turns 1 --core-arg=--headless --core-arg=--mode=push_to_talk "--core-arg=--mic-script=1.0:question.wav" "--core-arg=--key-script=0.8:down,3.4:up" --core-arg=--null-output
```
