# Aadi — Development Progress & Roadmap

> **Current status:** Phases 0–4 done for headsets (2026-12-03): `aadi-brain voice` talks, listens, can be interrupted and keeps only the heard words. Open: echo cancelling for open speakers. Next: Phase 5 (push-to-talk / wake word, skills, tray).

---

## Phase 0: Planning & Environment Setup
- [x] Initialize repository and `docs/` folder
- [x] Create `project overview.md`, `architecture.md`, and `progress.md`
- [x] Finalize architectural decisions (Rust + Python hybrid, Intel CPU/Iris Xe, incremental build, configurable settings)
- [x] Verify toolchains: Rust 1.99 (MSVC), uv 0.12, Python 3.12 for aadi-brain (Hermes: see Phase 2)
- [x] `GROQ_API_KEY` in `.env`; `aadi-brain doctor --ping` passes (first token ~580 ms cold, ~240 ms warm)

## Phase 1: Basic Project Structure & Configuration
- [x] `rust/` crate `aadi-core` and `python/` uv project `aadi-brain`
- [x] Shared `config.toml` + typed settings (`config.py` with pydantic, `config.rs` with serde); typos in keys are rejected
  - LLM connectors: `groq` (default `openai/gpt-oss-20b`, `reasoning_effort = "low"`), `openai`, `anthropic`, `custom` (base URL + key + model)
  - Speech: STT `quantization` + `provider` (`cpu` / `openvino` / `directml`), TTS `voice` / `quant` / `threads` / `speed`
  - Activation mode (`push_to_talk` / `always_on` / `wake_word`)
- [x] Logging to `logs/aadi-brain.log` + `Stopwatch` latency marks (first token, total)
- [x] `aadi-brain doctor` (settings, keys, Hermes, speech packages) and `aadi-brain chat` (streaming text chat; Ctrl+C = text-mode barge-in)
- [x] `aadi-core devices`, `meter`, `beep --flush-after-ms` on real hardware
- [x] Barge-in primitives: `Player::flush()` (measured 5–10 ms) and `played_frames()` (spoken-cursor source); `Conversation` keeps heard-only history
- [x] Tests: 23 pytest (config, context, connectors against a mock HTTP server, a real Ctrl+C mid-reply), 6 cargo tests (config, ring-buffer render/flush)

## Phase 2: Hermes Agent + Groq Core (Text-Only Prototype)
- [x] Aadi gets its own Hermes: the old install was removed completely, a fresh v0.23.6 lives at `%LOCALAPPDATA%\aadi\hermes` (its own memory, skills, `SOUL.md`); user `HERMES_HOME` points there
- [x] `agent/hermes_worker.py` under Hermes's Python: JSON-lines protocol (`run`, `delta`, `tool`, `approve`, `final`, `interrupt`, `heard`)
- [x] `agent/backends.py`: `DirectBackend` and `HermesBackend` behind one turn/commit interface; `aadi-brain chat --agent hermes`
- [x] Barge-in on real Hermes: Ctrl+C / early close → `hard_interrupt()`, history keeps only the heard words
- [x] Measured prompt size against Groq's 8K tokens/min: 5,778 → ~2,850 per request (guidance trimmed, toolsets `terminal` + `memory`)
- [x] Safety gate: dangerous commands wait for the user's yes (`allow? [y/N]` in text mode); deny on no, silence or barge-in
- [x] Verified end to end on real Hermes: file count in Downloads (bash), battery level (PowerShell from bash), denied `rm -rf` blocked
- [x] Spoken approval ("Before I do that, I need your OK ... Should I go ahead?" → yes/no), done in Phase 4
- [ ] Decide on skills: enable `skills` with unneeded bundled skills hidden, once the token budget allows (see architecture 3.4)

## Phase 3: Local Speech Pipeline (STT + TTS)
- [x] `speech/tts_phonon.py`: `ptts` streaming (async, on a worker thread), voice / quant / threads / speed from config, early stop within one 80 ms chunk
- [x] `speech/stt_parakeet.py`: `onnx-asr` Parakeet v3 int8 on numpy input, 6 threads, spin-then-stop threading
- [x] `speech/chunker.py`: clause/sentence chunker for streamed tokens, markdown and dash cleanup
- [x] `aadi-brain say | hear | voices | speech-bench`
- [x] Benchmarks: first audio ~65–90 ms, TTS RTF ~0.25, STT ~485 ms per 2.4–4.1 s sentence, round-trip WER ~5% (architecture 3.2)
- [x] Tried other STT providers: DirectML ~6x slower, OpenVINO fails on this model; CPU stays
- [x] Early transcription on the VAD's pause (done in Phase 4): the transcript is ready 0–170 ms after end of turn

## Phase 4: Real-Time Audio Core & Barge-In with Context Preservation
- [x] Ring-buffer playback with flush + played-frame counter (done early, in Phase 1)
- [x] Mic capture → 16 kHz resample (own windowed-sinc resampler) → Silero VAD v6.2.3 (`ort`), pre-roll, pause/resume, end of turn, max length
- [x] IPC bridge: WebSocket on 127.0.0.1:8765, JSON control + binary f32 PCM; loopback only, browsers refused; `aadi-brain voice` starts and stops aadi-core
- [x] Voice loop (`voice/loop.py`): idle / listening / thinking / speaking / asking; the floor (no reply while the user talks); a new request replaces a thinking turn
- [x] Barge-in controller in aadi-core: 200 ms of speech over a reply → flush (5–11 ms) → `barge_in` with played samples; late TTS audio dropped
- [x] Spoken cursor (`voice/cursor.py`): played samples → heard words per chunk, segments, tool-call boundaries → `commit(heard, interrupted=True)`
- [x] TTS 24 kHz → device rate in aadi-core
- [x] Test hooks: scripted WAV mic, virtual speaker with recording, `aadi-core vad FILE.wav`
- [x] Verified end to end with real models: single turn, barge-in with heard-text check against the recording, Hermes spoken approval (deny)
- [ ] AEC so barge-in works on open laptop speakers (until then: headset, or `[vad] barge_in = false`)
- [ ] Barge-in with a real voice on real speakers/headset (scripted so far; the earbuds played a reply without self-interrupting)
- [ ] Bluetooth output latency (~150–250 ms) makes "played" run slightly ahead of "heard"; subtract it if the cut words prove off

## Phase 5: Laptop Control Skills & UX Polish
- [ ] Activation modes: push-to-talk hotkey, always-on with mute hotkey, wake word (Parakeet writes the name as "Adi": match "Adi" and "Aadi")
- [ ] More Windows skills (media/volume, windows, clipboard, web search)
- [ ] Tray icon / status indicator (listening, thinking, speaking, interrupted)
- [ ] Spoken handling of Groq rate limits (connectors already fail fast with retry-after)

## Phase 6: Testing & Verification
- [x] Voice loop and spoken-cursor tests against a fake core (full reply, barge-in, barge-in while generating, noise holds the floor, new request replaces a turn, early transcript, spoken approval yes/no)
- [x] aadi-core tests: resampler, VAD segmenter, WebSocket server (round trip, browser refused, a new brain replaces the old)
- [x] STT/TTS streaming and cancellation tests (fake ptts for the stop path; `pytest -m slow` on the real models: round trip, barge-in stop, silence)
- [x] Hermes bridge tests against a fake worker: streaming, tool events, interrupt, heard commit, approvals (allow / deny / barge-in)
- [ ] Hermes tool calls and safety gate against the real install in CI-style runs (done by hand so far)
- [ ] End-to-end latency, echo rejection and multi-turn interruption QA on real mic/speakers

---

## Log
- **2026-12-03:** Scaffolded both halves. Found that the OpenAI/Anthropic SDKs moved to `httpx2`, `ptts` is the GGUF runtime for Phonon, and onnx-asr loads Parakeet v3 directly, so the STT/TTS settings were simplified. SDK auto-retries are off: on a 429 the OpenAI SDK slept through Retry-After (7 s in a test), which is too long for a voice turn. Flush test on Realtek speakers: ring cleared in 5–10 ms. Mic check: Intel Smart Sound array delivers signal; its noise gate outputs exact digital silence between sounds.
- **2026-12-03 (later):** Groq key added. `llama-3.1-8b-instant` returns 404 for this account (Groq lists it as enterprise-only now). This key can use `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`, so the default is now `openai/gpt-oss-20b` with low reasoning effort. Live two-turn chat works with history; first token 236–577 ms.
- **2026-12-03 (Hermes):** Removed the old Hermes v0.20.4 (`%LOCALAPPDATA%\hermes`: install, its sessions/memory, 5 skill junctions into `.agents\skills`, PATH entries, `HERMES_HOME`, its `.env` with an NVIDIA key). The Claude desktop app's browser-use connector ran `uvx` from that folder, so uv/uvx/uvw 0.12.5 were copied to `~\.local\bin` first. Installed Hermes v0.23.6 for Aadi at `%LOCALAPPDATA%\aadi\hermes`. A stray default home created by running `hermes` before `HERMES_HOME` was set was deleted the same minute.
- **2026-12-03 (Phase 2):** Bridge runs on real Hermes. Findings: Hermes's Groq reasoning rewrite breaks gpt-oss (fixed with `request_overrides`); Hermes's terminal is Git Bash on Windows, not PowerShell (rules fixed); Hermes auto-approves dangerous commands when embedded (fixed with an approval callback; also gave the worker a private stdin so commands can't eat protocol lines); first terminal command cost ~20 s (now pre-warmed at startup); every Groq model on this key is 8K tokens/min and cached tokens count. Timings: startup ~8 s warm, first token ~2 s on a first turn and ~0.35 s on follow-ups, ~0.6–2.3 s per API call. 35 pytest tests.
- **2026-12-03 (Phase 3):** Speech works locally. Phonon: 4 threads, first audio 65–90 ms, ~4x real time; 37 English voices, `speed` maps to the model's `duration_delta` (±0.5 ≈ ±22% length). Parakeet: transcribes Phonon's speech with ~5% word errors. Two CPU findings: onnxruntime's default 20 threads were 3–5x slower than 6, and its idle threads spinning after each call pushed Phonon's first audio from 70 to 340 ms; `session.force_spinning_stop` fixed both (STT ~485 ms). DirectML ~6x slower; OpenVINO crashes on this int8 export. The CPU ran at 60–90% of base clock during these runs (tent-mode limit). 54 fast + 3 slow tests.
- **2026-12-03 (Phase 4):** The voice loop runs. aadi-core: Silero VAD v6.2.3 through `ort` 2.0.0-rc.15 (~0.4 ms per 32 ms frame; the model needs the previous frame's last 64 samples as context), own streaming resampler, WebSocket server (`tokio-tungstenite`), barge-in flush in the core itself. aadi-brain: `voice` command, voice loop with the floor rule, spoken cursor, early transcription on pause, spoken approval. Scripted tests with Phonon-made user voices: "capital of France" answered with first audio 521 ms after end of turn; a long story cut after 5.2 s, history got exactly the heard prefix (checked against the recorded output) and the follow-up used it; real Hermes asked aloud before `rm -rf` and a spoken "no" denied it. On real hardware the default output is Bluetooth earbuds: a 6.4 s reply played to the end without self-interruption, and the room mic picked up other voices (so always-on needs Phase 5's push-to-talk or wake word). 20 cargo tests, 83 fast + 3 slow pytest.
