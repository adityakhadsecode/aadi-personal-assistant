# Aadi — Development Progress & Roadmap

> **Current status:** Phases 0–3 done (2026-12-03). Next: Phase 4 (real-time audio core, VAD, IPC and the voice loop with barge-in).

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
- [ ] Spoken approval ("May I delete …?" → yes/no) when the voice loop exists (Phase 4)
- [ ] Decide on skills: enable `skills` with unneeded bundled skills hidden, once the token budget allows (see architecture 3.4)

## Phase 3: Local Speech Pipeline (STT + TTS)
- [x] `speech/tts_phonon.py`: `ptts` streaming (async, on a worker thread), voice / quant / threads / speed from config, early stop within one 80 ms chunk
- [x] `speech/stt_parakeet.py`: `onnx-asr` Parakeet v3 int8 on numpy input, 6 threads, spin-then-stop threading
- [x] `speech/chunker.py`: clause/sentence chunker for streamed tokens, markdown and dash cleanup
- [x] `aadi-brain say | hear | voices | speech-bench`
- [x] Benchmarks: first audio ~65–90 ms, TTS RTF ~0.25, STT ~485 ms per 2.4–4.1 s sentence, round-trip WER ~5% (architecture 3.2)
- [x] Tried other STT providers: DirectML ~6x slower, OpenVINO fails on this model; CPU stays
- [ ] Partial transcription while the user speaks (hides most of the STT time) — with the VAD in Phase 4

## Phase 4: Real-Time Audio Core & Barge-In with Context Preservation
- [x] Ring-buffer playback with flush + played-frame counter (done early, in Phase 1)
- [ ] Mic capture → 16 kHz resample → Silero VAD (`ort`) with pre-roll
- [ ] IPC bridge (WebSocket; JSON control + binary PCM) between `aadi-core` and `aadi-brain`
- [ ] `IDLE` / `LISTENING` / `THINKING` / `SPEAKING` state machine (headset first)
- [ ] Barge-in controller: VAD speech during `SPEAKING` → flush + interrupt message with played frames
- [ ] Spoken cursor: map played frames → text per TTS chunk → `Conversation.add_assistant(heard, interrupted=True)`
- [ ] AEC so barge-in works on open laptop speakers

## Phase 5: Laptop Control Skills & UX Polish
- [ ] Activation modes: push-to-talk hotkey, always-on with mute hotkey, wake word (Parakeet writes the name as "Adi": match "Adi" and "Aadi")
- [ ] More Windows skills (media/volume, windows, clipboard, web search)
- [ ] Tray icon / status indicator (listening, thinking, speaking, interrupted)
- [ ] Spoken handling of Groq rate limits (connectors already fail fast with retry-after)

## Phase 6: Testing & Verification
- [ ] State machine and spoken-cursor unit tests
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
