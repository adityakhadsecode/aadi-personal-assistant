# Aadi — Development Progress & Roadmap

> **Current status:** Phases 0–8 done (2026-12-04): `aadi-brain voice` runs full-duplex with WebRTC AEC3 (`[audio] aec = true`), a **Liquid Glass Dynamic Notch** at the top of the screen (real-time WebGL refracted glass, live mic waveform, speaking orb + captions, clickable Allow/Deny approval card), a **Dark-Mica Settings Window** (editing `config.toml` and `.env`), system tray, global hotkeys, Windows tools (volume, media, apps/browsers/YouTube playback/windows, clipboard, Wikipedia, battery/brightness/power), and spoken safety approvals.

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
- [x] AEC so barge-in works on open laptop speakers (`rust/src/audio/aec.rs`: pure-Rust WebRTC AEC3 on speaker-callback reference stream, auto-bypassed on headphones, HMM transparent mode on)
- [x] Barge-in with a real voice on real speakers/headset (verified across 3 real human voice sessions, 45 turns, 18 real barge-ins; median first audio 736 ms without tools, 1,308 ms with tools)
- [ ] Bluetooth output latency (~150–250 ms) makes "played" run slightly ahead of "heard"; subtract it if the cut words prove off

## Phase 5: Laptop Control Skills & UX Polish
- [x] Activation modes in aadi-core's mic gate (`activation.rs`), `[activation] mode` or `aadi-core serve --mode`:
  - `push_to_talk` (default): hold Ctrl+Alt+A while talking (silence never ends the turn; releasing does), or tap it and speak one utterance; pressing it while Aadi talks cuts the reply
  - `always_on`: hands free, Ctrl+Alt+M mutes and unmutes
  - `wake_word`: hands free, but only utterances that name Aadi get an answer ("Hey Aadi, ..." or "..., Aadi?"); "Hey Aadi" alone opens the mic for the request; talking over a reply doesn't stop it unless it names Aadi
  - Earcons: rising two-note tone when the mic opens, falling when it closes, separate tones for mute/unmute (`sounds = false` turns them off)
- [x] Wake word matching on transcripts (`voice/wake.py`): phonetic squeeze so "Adi", "Aadi", "Addy", "Aadhi" and "Audie" match while "Andy", "Eddie", "add" and "audio" don't; a clipped "Hey A." counts as the name alone
- [x] Tray icon (`ui.rs`, `tray-icon` + `global-hotkey`): grey idle, green listening, amber thinking, blue speaking, violet asking, red slash when muted, hollow ring with no brain; menu: Talk, Stop speaking, Mute, Listening mode, Quit (asks the brain to exit, then stops)
- [x] Protocol 2: `activation`, `mic`, `speech_start.source`, `quit` (core → brain); `listen`, `status`, `shutdown` (brain → core). Ctrl+C in aadi-core exits cleanly so the tray icon goes away
- [x] Windows tools (`tools/`), shared by the direct backend (function calling) and Hermes (toolset `"aadi"`, proxied back to the brain):
  - `volume` (Core Audio COM), `media` (media keys), `apps` (open apps/websites/folders/settings pages via the Start menu list; switch, minimize, maximize, close, list windows), `clipboard`, `web_search` (Wikipedia; `show=true` opens a browser search), `system` (battery, brightness, lock, sleep, restart, shut down, cancel)
  - Sleep, restart and shut down ask a spoken yes/no first; restart/shut down run with a 30 s delay and can be cancelled
  - `aadi-brain tool [NAME [JSON]]` runs a tool by hand
- [x] Rate limits: a 429 with a short Retry-After (≤12 s, nothing said yet) is announced ("One moment, I'm being rate limited.") and retried twice; anything else is spoken as a plain sentence ("I've hit the language model's rate limit. Please ask me again in about 20 seconds.")
- [x] Each request carries the local time ("Current local time: ... (UTC+05:30)")
- [ ] Clipboard and power actions checked only in unit tests (not run on the real laptop, on purpose)
- [ ] A real voice saying just "Hey Aadi": Phonon's version transcribes as "Hey A." about half the time (handled), and Phase 6 found "A D", "R D", "ID" and a bare "Hey." (all handled now); a person's voice is untested

## Phase 6: Testing & Verification
- [x] Voice loop and spoken-cursor tests against a fake core (full reply, barge-in, barge-in while generating, noise holds the floor, new request replaces a turn, early transcript, spoken approval yes/no)
- [x] aadi-core tests: resampler, VAD segmenter, WebSocket server (round trip, browser refused, a new brain replaces the old)
- [x] STT/TTS streaming and cancellation tests (fake ptts for the stop path; `pytest -m slow` on the real models: round trip, barge-in stop, silence)
- [x] Hermes bridge tests against a fake worker: streaming, tool events, interrupt, heard commit, approvals (allow / deny / barge-in), Aadi tool calls proxied back to the brain
- [x] Activation tests: mic gate (hold, tap, listen, mute, timeouts, barge-in by key), key scripts, wake word matching, voice loop in push-to-talk and wake word modes, status updates, tray quit
- [x] Tool tests: argument checks, toolbox errors and timeouts, confirmations, app/settings/folder name matching, Wikipedia against a mock server, direct-backend tool loop (rounds, approvals, rate-limit retry), tool-call streaming for OpenAI-style and Anthropic APIs
- [x] Hermes tool calls and safety gate against the real install in CI-style runs: `pytest -m live` (an Aadi tool through the proxy, `rm -rf` on a temp folder asked and denied with the file still there, heard-only history after a cut), plus direct-backend answer and tool call and one spoken turn through aadi-core
- [x] End-to-end QA through the real core and models (`aadi-brain qa run`, 6 scenarios, a second Phonon voice as the user): latency, follow-ups, barge-in with a heard-text check against the recording, push to talk, wake word, tools. Direct: 6 of 6, median first audio 626 ms after end of speech. Hermes: 2 of 3 (first turn after launch 4.2 s)
- [x] Echo: `aadi-brain qa echo` measures the real speaker → mic path; laptop speakers at 14%: no echo, no self barge-in. Echo guard in the voice loop drops speech that repeats Aadi's own words
- [x] Voice metrics from real use (`logs/voice-metrics.jsonl`, no transcripts) and `aadi-brain qa report`
- [x] Hermes: per-turn token usage in the log (Hermes reports running totals); "One moment." when a Hermes turn is silent for 6 s (silent rate-limit retries)
- [ ] Echo on open speakers at normal volume (only 14% measured; run `qa echo --speaker Speakers` when it's OK to play sound)
- [x] Real human voice: wake word hit rate and barge-in (`qa report` collected 3 real sessions / 45 turns; Phase 7 added real-voice wake spellings and AEC3)

## Phase 7: Real-World Voice Polish & Acoustic Echo Cancellation
- [x] Analyze 3 live human voice sessions (`qa report` + `logs/aadi-brain.log`: 45 turns, median STT 55 ms with 80% early start, median first audio 736 ms plain / 1,308 ms with tools)
- [x] Implement pure-Rust **WebRTC AEC3** in `rust/src/audio/aec.rs` using lock-free speaker-callback reference tap (`playback.rs`), fixing open-speaker self-barge-in while auto-skipping headphones
- [x] Add `play_youtube` action and optional `browser` (`edge`, `chrome`, `firefox`, `brave`) to `apps` tool so *"play <song> on YouTube on Edge"* opens the top matching video directly without hallucinated video IDs
- [x] Fix URL regex for query strings without a path slash (`https://github.com?tab=repositories`) and add 60 s cooldown on Start-menu cache refresh
- [x] Expand wake-word matching for real-voice Parakeet transcripts (`"Ali"`, `"Yo bro Adi..."`, `"... Rd."`, `"Hey, are the open..."`) and ignore bare hesitation sounds (`"Uh"`, `"Um"`, `"Hm"`) so they never start or abort a turn
- [x] Verified: 44 cargo tests, `cargo clippy -- -D warnings` clean, release `aadi-core.exe` rebuilt, 216 fast pytest tests pass

## Phase 8: Liquid Glass Dynamic Notch & Settings Window
- [x] Embedded `tao` + `wry` (WebView2) UI thread in `aadi-core` (`rust/src/notch/mod.rs`, `win32.rs`, `settings.rs`) + lock-free audio RMS levels (`rust/src/levels.rs`)
- [x] **Liquid Glass Dynamic Notch** (`rust/ui/notch.html`): top-edge notch (solid black top fading into refracted glass via `WDA_EXCLUDEFROMCAPTURE` + WebGL shader, or `"frosted"` fallback), dynamic Win32 click region, live mic waveform, thinking/tool badge, audio-reactive speaking orb + captions, clickable Talk / Stop / Mute / Settings controls, and Allow / Deny approval card
- [x] **Dark-Mica Settings Window** (`rust/ui/settings.html` + `settings.rs`): Listening, Voice & audio, AI model, and Notch tabs; preserves comments in `config.toml`, writes API keys to `.env`, hot-applies listening mode changes live
- [x] Wired `aadi-brain` (`voice/link.py`, `voice/loop.py`, `voice_cli.py`) to stream `catalog` (Phonon voices), `heard`, `tool`, `say`, `notice`, `ask`, and `answered` events to the notch and handle clickable `ui_action` (`approve`/`deny`)
- [x] Verified: 52 cargo tests, `cargo clippy -- -D warnings` clean, release `aadi-core.exe` rebuilt, 217 fast pytest tests pass

---

## Log
- **2026-12-03:** Scaffolded both halves. Found that the OpenAI/Anthropic SDKs moved to `httpx2`, `ptts` is the GGUF runtime for Phonon, and onnx-asr loads Parakeet v3 directly, so the STT/TTS settings were simplified. SDK auto-retries are off: on a 429 the OpenAI SDK slept through Retry-After (7 s in a test), which is too long for a voice turn. Flush test on Realtek speakers: ring cleared in 5–10 ms. Mic check: Intel Smart Sound array delivers signal; its noise gate outputs exact digital silence between sounds.
- **2026-12-03 (later):** Groq key added. `llama-3.1-8b-instant` returns 404 for this account (Groq lists it as enterprise-only now). This key can use `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`, so the default is now `openai/gpt-oss-20b` with low reasoning effort. Live two-turn chat works with history; first token 236–577 ms.
- **2026-12-03 (Hermes):** Removed the old Hermes v0.20.4 (`%LOCALAPPDATA%\hermes`: install, its sessions/memory, 5 skill junctions into `.agents\skills`, PATH entries, `HERMES_HOME`, its `.env` with an NVIDIA key). The Claude desktop app's browser-use connector ran `uvx` from that folder, so uv/uvx/uvw 0.12.5 were copied to `~\.local\bin` first. Installed Hermes v0.23.6 for Aadi at `%LOCALAPPDATA%\aadi\hermes`. A stray default home created by running `hermes` before `HERMES_HOME` was set was deleted the same minute.
- **2026-12-03 (Phase 2):** Bridge runs on real Hermes. Findings: Hermes's Groq reasoning rewrite breaks gpt-oss (fixed with `request_overrides`); Hermes's terminal is Git Bash on Windows, not PowerShell (rules fixed); Hermes auto-approves dangerous commands when embedded (fixed with an approval callback; also gave the worker a private stdin so commands can't eat protocol lines); first terminal command cost ~20 s (now pre-warmed at startup); every Groq model on this key is 8K tokens/min and cached tokens count. Timings: startup ~8 s warm, first token ~2 s on a first turn and ~0.35 s on follow-ups, ~0.6–2.3 s per API call. 35 pytest tests.
- **2026-12-03 (Phase 3):** Speech works locally. Phonon: 4 threads, first audio 65–90 ms, ~4x real time; 37 English voices, `speed` maps to the model's `duration_delta` (±0.5 ≈ ±22% length). Parakeet: transcribes Phonon's speech with ~5% word errors. Two CPU findings: onnxruntime's default 20 threads were 3–5x slower than 6, and its idle threads spinning after each call pushed Phonon's first audio from 70 to 340 ms; `session.force_spinning_stop` fixed both (STT ~485 ms). DirectML ~6x slower; OpenVINO crashes on this int8 export. The CPU ran at 60–90% of base clock during these runs (tent-mode limit). 54 fast + 3 slow tests.
- **2026-12-03 (Phase 4):** The voice loop runs. aadi-core: Silero VAD v6.2.3 through `ort` 2.0.0-rc.15 (~0.4 ms per 32 ms frame; the model needs the previous frame's last 64 samples as context), own streaming resampler, WebSocket server (`tokio-tungstenite`), barge-in flush in the core itself. aadi-brain: `voice` command, voice loop with the floor rule, spoken cursor, early transcription on pause, spoken approval. Scripted tests with Phonon-made user voices: "capital of France" answered with first audio 521 ms after end of turn; a long story cut after 5.2 s, history got exactly the heard prefix (checked against the recorded output) and the follow-up used it; real Hermes asked aloud before `rm -rf` and a spoken "no" denied it. On real hardware the default output is Bluetooth earbuds: a 6.4 s reply played to the end without self-interruption, and the room mic picked up other voices (so always-on needs Phase 5's push-to-talk or wake word). 20 cargo tests, 83 fast + 3 slow pytest.
- **2026-12-04 (Phase 5):** Activation, tray and tools work end to end. Scripted runs with Phonon-made voices (`--key-script` drives the talk key): push to talk answered a held-key question and a tapped-key question and never heard speech with the key up; wake word ignored "I think the meeting moved to Thursday afternoon", answered "Hey Aadi, what's my battery level?" (first audio 1.1 s after end of speech, tool included) and "What's my battery level, Aadi?", and "Hey Aadi." alone opened the mic for "What time is it?". Real Hermes ran the battery and volume tools through the proxy (3 API calls, ~9.9K prompt tokens, so the third call waited on Groq's 8K tokens/min). Findings: Ctrl+Alt+Space was already taken by another app, so the talk key is Ctrl+Alt+A; Groq's `browser_search` tool is rejected for these 8K-TPM models, this key has no `compound` models and DuckDuckGo answers bots with a challenge, so lookups use the Wikipedia API (news and weather open a browser search instead); Hermes reserves the name `web_search` even with its web toolset off, so Aadi's goes in as `aadi_web_search`; Parakeet hears a short "Aadi" as "Adi", "Audie", "Audi" or a clipped "A" (all handled); the Windows zone name ("Sri Lanka Standard Time") was read out in time answers, so the prompt now gives the UTC offset; after a tool turn gpt-oss once claimed it had no clock, fixed by saying the time line answers time questions. 39 cargo tests, 163 fast + 3 slow pytest.
- **2026-12-04 (Phase 6):** End-to-end QA works on the real core and models. aadi-core got a fed mic (`--mic-feed`: the brain injects WAVs and key presses when it chooses, e.g. while Aadi is talking), `--record-mic`, device overrides, `--no-barge-in` and `vad --over-reply --json`. `aadi-brain qa run` (6 scenarios, Phonon's Harper voice as the user): direct backend 6 of 6, median first audio 626 ms after the core's end of speech (332–958 ms, 872 ms with the battery tool), speaker stopped 231–237 ms after being talked over, and history kept exactly what the recording shows up to the cut, one word short by design. Findings: Parakeet also writes "Aadi" as "A D", "R D", "RD", "ID", or drops it ("Hey."), so wake matching now reads spelled-out letters by sound and takes a greeting of ≥ 560 ms alone as the name (opens the mic, never answers); Hermes reports running session token totals, which looked like history growth (2.8K, 5.7K, 8.5K... across `reset`), so the worker now logs per-turn usage (2,825 each, checked); five Hermes turns in a minute exceed Groq's 8K tokens/min and Hermes then waits silently (15.8 s seen), so Aadi says "One moment." after 6 s of silence; Hermes's first turn after launch spends ~3.5 s before its request (4.2 s first audio), left as is because a warm-up request costs 2.8K tokens. Echo guard added (speech that repeats Aadi's own recent words is dropped). `qa echo` on the laptop speakers at 14% (by mistake: the default output had switched from the earbuds, at ~3:36 AM): no echo, the mic array sent digital silence 92% of the time; the command now names the speaker and volume and waits 3 s before playing. Voice metrics from real use go to `logs/voice-metrics.jsonl` (`qa report`). `pytest -m live`: 6 of 6 in 134 s (Hermes safety gate denied `rm -rf` on a temp folder, file kept). 40 cargo tests, 207 fast + 3 slow + 6 live pytest.
- **2026-12-04 (Phase 7):** Reviewed telemetry and logs from 3 live human sessions (45 turns). On open speakers without earbuds, Aadi's voice triggered VAD barge-in ~600–800 ms into replies before the Python echo guard could see the transcript; fixed at the root with pure-Rust WebRTC AEC3 (`aec3` 0.4 in `rust/src/audio/aec.rs`, fed from the real-time speaker callback ring in `playback.rs`, NS/AGC2 off, HMM transparent mode on, auto-bypassed on headphone/earbud devices). Also fixed four real-use paper cuts from the logs: `https://github.com?tab=repositories` missed `_URL` and re-ran `Get-StartApps` 4 times; `"play <song> on YouTube on Edge"` needed real YouTube video resolution (`action="play_youtube"`) and named-browser launching (`browser="edge"`); real-voice wake-word transcripts (`"Hello Ali"`, `"Yo bro Adi"`, `"... Rd."`, `"Hey, are the open..."`) needed matching rules; and bare `"Uh"`/`"Um"` fillers while `thinking` were aborting active turns. 44 cargo tests, 216 fast pytest tests.
- **2026-12-04 (Phase 8):** Built the **Liquid Glass Dynamic Notch** and **Settings Window** directly in `aadi-core` (`tao` + `wry` WebView2, `rust/src/notch/`, `rust/ui/notch.html`, `rust/ui/settings.html`). The notch hugs the top center of the screen with black-to-glass WebGL refraction over the live desktop backdrop (`WDA_EXCLUDEFROMCAPTURE`, or `[ui] glass = "frosted"`), 30 Hz mic/TTS amplitude meters (`levels.rs`), live captions, tool status, hover controls, and clickable Allow/Deny approvals. The dark-Mica Settings window edits `config.toml` (preserving comments via `toml_edit`) and `.env` (API keys), and receives the Phonon voice catalog from `aadi-brain`. Wired `ui` events and `ui_action` approvals in `aadi-brain`. 52 cargo tests, 217 fast pytest tests.
