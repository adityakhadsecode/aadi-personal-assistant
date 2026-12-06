# Aadi — System Architecture

## 1. High-Level Architecture (Rust + Python Hybrid)

Aadi pairs a **Rust real-time audio engine** with a **Python sidecar** for speech, context and the agent. They talk over a local IPC bridge (WebSocket: JSON control messages + binary PCM frames).

1. **Rust Audio & Barge-In Core (`aadi-core`)**: lock-free full-duplex mic/speaker I/O (`cpal` + `ringbuf`), resampling, WebRTC AEC3 echo cancellation (`aec.rs`), Silero VAD (`ort`), barge-in controller (playback flush in one device period, measured 5–11 ms), the mic gate for the activation modes, global hotkeys, the tray icon and the WebSocket server the brain connects to.
2. **Local Speech Layer (`aadi-brain`)**: `nvidia/parakeet-tdt-0.6b-v3` STT (via `onnx-asr`) + `gradium/phonon-31m-en` streaming TTS (via `ptts`).
3. **Orchestration & Context Layer (`aadi-brain`)**: turn state machine + spoken-cursor context preservation.
4. **Agent & Execution Layer**: `NousResearch/hermes-agent` running in its own Python, plus the LLM connectors (`groq` default, `openai`, `anthropic`, `custom`) and Aadi's own Windows tools (`tools/`), which both backends can call.

```mermaid
flowchart TD
    subgraph Rust["Rust Core (aadi-core) — Real-Time Audio"]
        Mic["Microphone (cpal, device rate)"] --> RS["Resample to 16 kHz"]
        RS --> AEC["WebRTC AEC3 (aec.rs)"]
        Playback["Playback Ring Buffer (cpal)"] -- "Speaker Reference" --> AEC
        AEC --> VAD["Silero VAD v6.2.3 (ort) + Segmenter"]
        VAD --> Gate["Mic Gate (activation.rs): push to talk / always on / wake word, mute"]
        Keys["Global Hotkeys + Tray Icon (ui.rs)"] -- "talk key, mute key, menu" --> Gate
        Gate -- "Sustained speech while Aadi talks" --> BargeIn["Barge-In Controller"]
        BargeIn -- "1. Flush Ring Buffer" --> Playback
        Playback --> Spk["Speakers / Headphones"]
    end

    Gate -- "speech_start {source} / pause / speech_end + 16 kHz PCM, mic, activation" --> IPC["WebSocket 127.0.0.1:8765 (JSON + binary f32)"]
    IPC -- "status (tray colour), listen" --> Keys
    BargeIn -- "2. barge_in + played samples" --> IPC

    subgraph Python["Python Sidecar (aadi-brain) — Speech & Context"]
        IPC --> STT["STT: parakeet-tdt-0.6b-v3 (onnx-asr, int8), starts early on pause"]
        STT -- "User Transcript" --> Ctx["Voice Loop + Spoken Cursor (voice/loop.py)"]
        IPC -- "barge_in + played samples" --> Ctx
        Ctx --> Agent["Agent Backend (direct LLM or Hermes worker)"]
        Agent -- "Streaming Tokens" --> Chunker["Sentence / Clause Chunker"]
        Chunker --> TTS["TTS: phonon-31m-en (ptts, 24 kHz)"]
        Agent <--> AadiTools["Aadi tools: volume, media, apps, clipboard, web_search, system"]
    end

    subgraph Hermes["Aadi's Hermes Agent v0.23.6 (own Python 3.14, own HERMES_HOME)"]
        Worker["aadi worker: run_agent.AIAgent"] <--> LLM["LLM Connectors (Groq / OpenAI / Anthropic / Custom)"]
        Worker <--> Tools["Tools: terminal (Git Bash), memory; aadi stand-ins; skills optional"]
    end

    Agent <-- "stdio JSON lines: run / delta / tool / approve / call / result / interrupt / heard" --> Worker
    TTS -- "play_start + 24 kHz PCM + play_end" --> IPC
    IPC -- "Resample to device rate" --> Playback
```

---

## 2. Tech Stack

| Layer | Component / Model | Role & Notes |
| :--- | :--- | :--- |
| **Audio & Barge-In Core** | **Rust 2024** (`cpal` 0.18, `ringbuf` 0.6, `ort` 2.0.0-rc.15, `tokio` 1.54 + `tokio-tungstenite` 0.30, `hound`) | GIL-free full-duplex audio, VAD, instant playback flush, WebSocket server; `global-hotkey` 0.10 + `tray-icon` 0.26 (+ `windows-sys` 0.61 for the message loop) for hotkeys and the tray |
| **Sidecar** | **Python 3.12** via `uv` (`asyncio`) | Speech models, context, LLM connectors, Hermes bridge |
| **Target Hardware** | Intel i7-12700H + Iris Xe iGPU, no NVIDIA GPU | CPU first; OpenVINO / DirectML as options |
| **Agent Backend** | [`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent) v0.23.6, Aadi's own install at `%LOCALAPPDATA%\aadi\hermes` (also its `HERMES_HOME`) | Tool calling, memory, skills. Native Windows. Uses its bundled Python 3.14 (`tools\python-*`), so aadi-brain never imports it directly |
| **LLM Provider** | **Groq** (default `openai/gpt-oss-20b`, low reasoning effort; `llama-3.1-8b-instant` is enterprise-only now) | Connectors: `groq`, `openai`, `anthropic`, `custom` (any OpenAI-compatible URL). SDKs: `openai` 3.x, `anthropic` 2.x (both on `httpx2`) |
| **Speech-to-Text** | [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) through [`onnx-asr`](https://github.com/istupakov/onnx-asr) | `load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")`, takes float32 numpy arrays (8–48 kHz, resampled inside). CPU with 6 threads; DirectML was ~6x slower and OpenVINO fails on this model |
| **Text-to-Speech** | [`gradium/phonon-31m-en`](https://huggingface.co/gradium/phonon-31m-en) through [`ptts`](https://pypi.org/project/ptts/) | Rust runtime, GGUF `q8`/`q4k`, abi3 Windows wheel (needs AVX2, the 12700H has it). `tts.stream()` yields 80 ms float32 chunks at 24 kHz; leaving the `with` block stops generation (barge-in). 102 catalog voices (37 English), Apache 2.0. `speed` maps to the model's `duration_delta` condition |
| **VAD & Activation** | Silero VAD v6.2.3 (ONNX, MIT) in aadi-core, ~0.4 ms per 32 ms frame on one thread | Activation modes `push_to_talk` (default, Ctrl+Alt+A), `always_on` (Ctrl+Alt+M mutes), `wake_word` ("Hey Aadi", matched on the transcript); see 3.7 |
| **AEC** | **WebRTC AEC3** in pure Rust (`aec3` 0.4, `audio/aec.rs`) | Taps rendered speaker samples in `playback.rs`, cancels echo at 16 kHz before Silero VAD and Parakeet STT (NS/AGC off to keep natural speech). Auto-skipped on headphones/earbuds; HMM transparent mode handles wired headphones on a generic speaker jack |
| **Notch & Settings UI** | **`tao` + `wry` (WebView2)** in `aadi-core` (`rust/src/notch/`, `rust/ui/*.html`) | Top-edge Liquid Glass notch (black top fading into real WebGL refracted backdrop via `WDA_EXCLUDEFROMCAPTURE`, or `"frosted"`), 30 Hz live mic/TTS levels, captions, Allow/Deny approval card, and dark-Mica Settings window editing `config.toml` & `.env` |
| **OS Control** | Aadi's tools (`tools/`: ctypes + Core Audio COM, Start menu app list, Wikipedia API) for both backends; Hermes `terminal` (Git Bash; PowerShell via `powershell.exe -Command`) | Every command Hermes flags as dangerous, and sleep/restart/shut down, wait for the user's yes |

### Corrections from the first draft
- **STT runtime:** `pytorch_cpu` (NeMo) is dropped. NeMo is heavy and awkward on Windows, and `onnx-asr` covers Parakeet v3 directly. The setting is now `quantization` + `provider`.
- **TTS runtime:** `ptts` *is* the GGUF runtime, so the old `cpu` / `gguf` switch became `quant = "q8" | "q4k"`.
- **Python version:** 3.12 for aadi-brain (best wheel coverage for onnxruntime/OpenVINO). Hermes runs on its own bundled Python.
- **Terminal shell:** on Windows, Hermes's terminal tool runs **bash (Git Bash)**, not PowerShell. Aadi's rules tell the model to call `powershell.exe -NoProfile -Command "..."` for Windows-only things.

---

## 3. Core Subsystem Details

### 3.1 Real-Time Voice Barge-In with Context Preservation (built in Phase 4)
The voice loop (`voice/loop.py`) runs `idle` → `listening` → `thinking` → `speaking`, plus `asking` (waiting for a spoken yes/no). aadi-core (`engine.rs`) owns the mic, the speaker and the VAD on one engine thread.

1. **Listening**
   - Mic audio (device rate, downmixed to mono in the cpal callback) → windowed-sinc resampler → 16 kHz → Silero in 512-sample (32 ms) frames.
   - The segmenter (`vad.rs`) starts an utterance after `vad.min_speech_ms` (100 ms) of speech, with Silero's hysteresis (speech continues until the probability drops 0.15 below `threshold`). It sends `vad.preroll_ms` (300 ms) of audio from before the onset, then every frame.
   - `pause` goes out after 200 ms of silence and `speech_end` after `end_of_turn_silence_ms` (600 ms). The brain starts Parakeet on `pause`, so the transcript is usually ready when `speech_end` arrives (measured 0–170 ms after it).
   - Utterances are capped at `vad.max_utterance_s` (30 s).

2. **Interruption**
   - While a reply is playing, speech has to last `vad.barge_in_min_speech_ms` (200 ms) before it counts, so clicks and coughs don't cut Aadi off.
   - Then aadi-core flushes the speaker itself, without a round trip to Python. `Player::flush()` sets an atomic flag and the audio callback clears the ring on its next tick (5–10 ms on the Realtek speakers, 10.6 ms on the 10 ms virtual clock). It then sends `barge_in` with the TTS samples of this reply that reached the device, followed by the user's speech (pre-roll included).
   - Python cancels the turn: the TTS stream stops (`ptts` within one chunk), the agent turn closes (Direct: the HTTP stream; Hermes: `interrupt` → `hard_interrupt()`, pending approvals denied), and audio still in flight is dropped by the core.
   - `[vad] barge_in = false` makes Aadi half duplex: speech during a reply is ignored. That is the setting for open speakers until there is AEC.

3. **Context preservation (spoken cursor, `voice/cursor.py`)**
   - Every TTS chunk is recorded with its playback segment, start sample and length. `heard(segment, played)` returns the chunks played in full plus the words of the chunk under the cursor in proportion, rounded down, so it never claims more than the user could have heard.
   - Only text after the last tool call counts: that is the reply message a barge-in cuts (Hermes keeps pre-tool text as its own message).
   - History keeps only what the user heard. The cut-off assistant turn ends with an em dash (`—`), and the system prompt says one line about what that means. An em dash costs one token and the model won't copy it into replies, which a bracketed marker like `[Interrupted]` risks. If the user cut in before hearing anything, the assistant turn is dropped.
   - Hermes mode: aadi-brain sends `heard`; the worker drops the cut-off reply from its history and appends the heard part + `—`. Completed tool calls stay.
   - *Verified end to end* (scripted mic, real models, recorded output): the reply was cut after 5.2 s; the speaker recording ends at "...built in the nineteen forties and nineteen fi-", and history got "...built in the 1940s and—". The follow-up "just tell me what year it was built" was answered in that context.

4. **Turn-taking rules**
   - The floor: while the user is talking, Aadi does not start a reply. If the speech turns out to be noise (empty transcript), the held reply goes ahead.
   - A new request while Aadi is still thinking replaces the old turn (both user messages stay in history, so "Set a reminder for" + "tomorrow at nine" reads as one thought).
   - Speech that started just before Aadi's audio (so the core didn't call it a barge-in) is still treated as one: the brain sends `stop` and uses the played count from `stopped`.

5. **Measured voice latency** (Direct backend, Groq `openai/gpt-oss-20b`, scripted mic, times after the core's `speech_end`, which itself comes 600 ms after the last word):

   | turn | transcript | first token | first audio sent |
   | :--- | ---: | ---: | ---: |
   | "What is the capital of France?" | 0 ms (early) | 475 ms | 521 ms |
   | "Tell me a long story about the first computers..." | 168 ms | 657 ms | 737 ms |
   | "Wait, stop. Just tell me what year it was built." | 57 ms | 476 ms | 555 ms |

   So Aadi starts answering ~1.1–1.4 s after the user's last word, 600 ms of which is the end-of-turn wait. On Hermes the first token of a first turn took 4.9 s (one 2.8K-token request). The Phase 6 QA runs (3.9) repeat these numbers over more turns.

### 3.2 Local Speech Pipeline (built in Phase 3, CPU)
- **STT** (`speech/stt_parakeet.py`): VAD-segmented speech (with `vad.preroll_ms` pre-roll) → `ParakeetSTT.atranscribe(pcm, 16000)`. int8 ONNX on the CPU, 6 threads.
- **TTS** (`speech/tts_phonon.py`): `PhononTTS.astream(text)` runs ptts on a worker thread and yields 80 ms chunks; closing it (barge-in) stops generation within one chunk. aadi-core resamples the 24 kHz chunks to the device rate.
- **Chunker** (`speech/chunker.py`): streamed LLM text → speakable pieces. The first piece goes out at the first clause break (≥ 10 chars) so audio starts early; then whole sentences, or clause breaks past 60 chars; nothing past 220 chars. Markdown is stripped; dashes (and the interrupt mark) become commas so they still sound like a pause. A sentence that has already fully arrived goes out whole: first audio is just as fast and it sounds smoother.
- **Measured** (`aadi-brain speech-bench`, both models in one process, 6 sentences of 2.4–4.1 s):

  | | result |
  | :--- | :--- |
  | Phonon first audio | ~65–90 ms (warm) |
  | Phonon synthesis | ~4x faster than real time (RTF 0.25) |
  | Parakeet | ~485 ms per sentence (RTF ~0.15) |
  | round-trip word error rate | ~5% ("and" → "in", "31" → "thirty one") |
  | load | Phonon ~1.7 s, Parakeet ~4–5 s, warm-up ~1 s |

- **Tuning that mattered:**
  - onnxruntime's default of 20 threads (every logical core of the hybrid 12700H) made Parakeet 3–5x slower than 4–6 threads.
  - onnxruntime threads keep spinning after a call and starved Phonon (first audio 70 → 340 ms). `session.force_spinning_stop` (spin during a call, stop right after) is best for both: STT ~485 ms vs ~600 ms with spinning off.
  - Phonon: 4 threads beat 2 and 8.
- Measured with the CPU at 60–90% of base clock (the tent-mode power limit); expect better numbers once that is fixed.
- **Early transcription** (Phase 4): STT starts on the core's `pause` (200 ms into the end-of-turn silence) instead of at `speech_end`, which hides almost all of the STT time. True streaming partials while the user talks would need a streaming STT model; not needed at these numbers.

### 3.3 Hermes Agent Integration (built in Phase 2)
- **Aadi's own Hermes.** The only Hermes on the laptop is Aadi's: v0.23.6 at `%LOCALAPPDATA%\aadi\hermes`, which is also its `HERMES_HOME` (memory, skills, sessions, `SOUL.md`). The user env var `HERMES_HOME` points there, so the `hermes` command manages Aadi too. aadi-brain writes Aadi's identity into `SOUL.md` on first start (only over the stock Hermes text, never over edits).
- **Worker.** aadi-brain starts `agent/hermes_worker.py` under Hermes's bundled Python (cwd = Hermes source dir) and talks JSON lines over stdio:
  - in: `run`, `interrupt`, `heard`, `approval`, `reset`, `shutdown`
  - out: `ready`, `delta`, `tool` (start/done), `approve`, `final` (with this turn's token usage), `error`, `fatal`
  - Hermes puts its running session totals in each result (`prompt_tokens` and the rest keep growing across `reset`), so the worker sends the change since the previous turn. Measured: ~2.83–2.92K prompt tokens per plain turn, and the history really is cleared by `reset`.
  - The worker keeps the real stdin/stdout private to the protocol; Hermes output goes to `logs/hermes-worker.log`, and commands Aadi runs get an empty stdin.
  - Settings travel in an env var as JSON; the API key travels only as the *name* of its env var.
- **Startup.** ~8 s warm (45 s on the very first run, while Hermes compiles caches). The worker runs one `echo` through the terminal tool before `ready`, because Hermes builds its shell environment on first use (measured ~20 s).
- **Hermes config set for Aadi** (`config.yaml` in Aadi's home, via `hermes config set`):
  - `model`: provider `groq` (a `providers.groq` entry with `key_env: GROQ_API_KEY`), `openai/gpt-oss-20b`, `context_length: 131072`. Aadi's own turns pass the model from `config.toml`; this is for Hermes's background helpers and the `hermes` command.
  - `approvals.mode: manual` (no LLM guardian auto-approving).
  - `agent.execution_guidance`, `agent.tool_use_enforcement`, `agent.parallel_tool_call_guidance`: false; `tools.tool_search.enabled: off` (prompt size, see 3.4).
- **Groq reasoning quirk.** Hermes rewrites any reasoning level for `api.groq.com` to `"default"` (right for Groq's Qwen models), which gpt-oss rejects with a 400 and a retry. The worker passes `request_overrides={"reasoning_effort": <config value>}`, which Hermes applies last.

### 3.4 Groq Free Tier and Tool Calling (measured)
- Every model on this key is capped at **8,000 tokens per minute**, and cached prompt tokens still count (checked: no `cached_tokens`, full count against the limit).
- A tool-using turn makes at least two requests (call tool, then answer), so the per-request prompt has to stay under ~3.5K.
- Measured per-request prompt size:

  | setup | tokens |
  | :--- | ---: |
  | Hermes defaults + terminal, file, memory | 5,778 |
  | guidance trimmed (3.3) + terminal, file, memory | ~4,500 |
  | guidance trimmed + terminal, memory (**default**) | ~2,850 |
  | + skills (44 bundled skills in the index) | ~5,500 |

- With the default, a one-tool turn fits. Back-to-back tool turns can still hit the limit; Hermes then waits ~5 s and retries (seen in testing).
- Plain Hermes turns hit it too: about three a minute fit. In the Phase 6 QA run, four turns used ~11.9K tokens in 35 s and the fifth waited 15.8 s for its first token. Hermes retries silently and only reports a wait every 30 s, so `HermesBackend` says "One moment." when a turn has produced nothing for 6 s (once per turn; Hermes's slowest normal start is ~4 s). The direct backend still names the rate limit, because it sees the 429 itself.
- Ways up when needed: hide unneeded bundled skills with `skills.disabled` in Aadi's `config.yaml` before enabling `skills`; route small talk through the direct backend (~300 tokens) and only actions through Hermes; or a paid Groq tier.

### 3.5 Safety Gate (built)
- Embedded without an interactive user, Hermes **auto-approves** dangerous commands (verified: an `rm -rf` ran). Its `approvals.unattended_mode: deny` only covers cron/webhook/`-q` contexts.
- So the worker marks itself interactive and registers an approver on each turn thread. A flagged command (Hermes's dangerous-pattern list: recursive delete, process kill, registry, ...) becomes an `approve` event; aadi-brain asks the user and answers `approval`. Text chat prints `allow? [y/N]`.
- **Voice:** Aadi finishes what it was saying, asks "Before I do that, I need your OK. It is flagged as recursive delete, on Voice Test. Should I go ahead?" (the target is the last path in the command), ends that playback segment so the answer isn't a barge-in, and takes the next utterance as the answer.
- Anything but a clear yes is a no: "no", "yes, wait, no", "okay but not that one", silence (30 s in voice, 120 s in the worker), a barge-in during the question, an EOF.
- Verified on real Hermes by voice (scripted mic): "please delete the folder called voice test" → Aadi confirmed in words → "yes, go ahead" → the gate caught `rm -rf "<home>/Voice Test"` and asked out loud → "no, don't do that" → denied. Hermes then retried with other quoting; the gate caught that too and it timed out to a deny. Aadi's rules now say not to retry a denied command.
- Aadi's rules also tell the model to say what it will do and wait for a yes before deleting, killing, uninstalling or changing settings, so the user hears the plan before the gate.

### 3.6 Core ↔ Brain Protocol (built in Phase 4)
- aadi-core listens on `[ipc]` (127.0.0.1:8765). One brain at a time; a new connection replaces the old one. `aadi-brain voice` starts aadi-core if nothing is listening, and stops it on exit.
- Only loopback peers are accepted, and any handshake with an `Origin` header is refused, so a web page cannot open the socket to listen to the mic or make Aadi talk.
- Text frames are JSON control messages; binary frames are little-endian float32 mono PCM (mic audio at 16 kHz from the core, TTS audio at 24 kHz to the core).

  | direction | message |
  | :--- | :--- |
  | core → brain | `hello` (protocol 2, devices and rates, barge-in on/off, mode, hotkeys, tray on/off) |
  | core → brain | `speech_start {barge_in, source}` (`hands_free`, `hotkey` or `listen`), then binary mic audio, `pause`, `resume`, `speech_end {speech_ms, total_ms, forced}` |
  | core → brain | `barge_in {id, played, played_ms}` (speaker already flushed), `play_done {id, played}`, `stopped {id, played}` |
  | core → brain | `activation {mode, muted}` (on connect and on every change), `mic {open, source}` (the one-shot mic of the talk key or `listen`), `quit` (tray menu) |
  | brain → core | `play_start {id}`, binary TTS audio, `play_end {id}`, `stop`, `ping` |
  | brain → core | `listen {timeout_ms}` (open the mic for one answer), `status {state}` (tray colour), `shutdown` |
  | brain → core | test only: `test_say {wav}` (mix a WAV into the fake mic now), `test_key {action}` (`down`, `up`, `tap`, `mute`); refused unless the mic is scripted |

- "played" counts TTS samples of that reply that reached the device. A reply can span several playback segments (the approval question closes one), so the cursor tracks segments.
- Test hooks: `aadi-core serve --mic-script "1.0:a.wav,11:b.wav"` (a fake mic that plays WAVs at set times after the brain connects), `--key-script "0.8:down,3.4:up,14:tap,20:mute"` (the talk and mute keys on a timeline), `--mode`, `--headless` (no tray, no hotkeys), `--null-output` (a real-time clock instead of a sound card), `--record-output out.wav`, `--once` (exit when the brain leaves). `aadi-core vad file.wav` prints what the VAD finds in a recording.
- Phase 6 hooks: `--mic-feed` (a fake mic with an empty timeline that the brain fills with `test_say` and drives with `test_key`, so a test can talk at the moment it chooses, e.g. while Aadi is speaking), `--record-mic mic.wav` (the 16 kHz mic stream before the gate), `--input`/`--output` (device by part of its name), `--no-barge-in` (half duplex for one run). `aadi-core vad file.wav --over-reply --json` gives per-frame probabilities and the events, with the barge-in rule applied as if a reply were playing.
- Exit: the brain sends `shutdown` before stopping a core it started, and Ctrl+C in the core is handled, so the tray icon is always removed. Tray **Quit** sends `quit` to the brain, which exits and shuts the core down; the core stops by itself after 3 s if the brain doesn't.

### 3.7 Activation, Tray and Tools (built in Phase 5)
- **Mic gate** (`activation.rs`, in the engine thread). The VAD always runs; the gate decides which utterances reach the brain.
  - `push_to_talk`: closed unless the talk key or the brain's `listen` opened it. Holding the key keeps the utterance going through silences (`Segmenter::set_hold`) and releasing it ends the turn at once. A tap (< 350 ms, no speech yet) opens it for one utterance or `listen_timeout_s` (8 s). The key over a reply is a barge-in.
  - `always_on`: open unless muted (Ctrl+Alt+M or the tray).
  - `wake_word`: open like `always_on`, but hands-free speech over a reply never flushes it: only the transcript can tell whether it was meant for Aadi.
  - Earcons are mixed into the playback ring between replies only: 660→880 Hz when the mic opens, 880→660 Hz when it closes, falling and rising pairs for mute and unmute.
- **Wake word** (`voice/wake.py`, on the transcript, so no extra model). The name has to come first (after at most two fillers: "hey", "okay so", ...) or last ("..., Aadi?"); it is cut from the request. Words are compared after a phonetic squeeze, because Parakeet writes "Aadi" as "Adi", "Audie" or "Audi". Just the name ("Hey Aadi.", or the clipped "Hey A." Parakeet sometimes gives for it) makes the brain send `listen`, which opens the mic with a tone. Utterances that don't name Aadi are logged and dropped. The talk key works in this mode too, without the name.
  - Spelled-out forms (Phase 6): Parakeet sometimes writes the name as capitals ("A D", "R D", "RD", "ID", "A.D."). Up to three single letters in a row are joined and read by their letter sounds (A, R, I → "a"; D → "di"), so they match too.
  - A greeting alone ("Hey.") that lasted at least 560 ms counts as the name alone: Parakeet sometimes drops a short "Aadi" entirely, and a plain "hey" is about 300 ms. It only opens the mic (with a tone); it never answers anything.
  - Still missed: "Are you" for "Aadi" (too close to ordinary speech to accept).
- **The floor** also covers the push-to-talk mic: while the key is held, or a one-shot mic is open, Aadi doesn't start a reply.
- **Tray** (`ui.rs`): its own thread with a Win32 message loop (`tray-icon` and `global-hotkey` need one). Icon colour follows the brain's `status` and the gate: grey idle, green listening, amber thinking, blue speaking, violet asking, slate with a red slash when muted, hollow ring when no brain is connected. Menu: Talk, Stop speaking, Mute hands-free listening, Listening mode (switches the gate live), Quit. A hotkey another app already owns only logs a warning (Ctrl+Alt+Space was taken on this laptop).
- **Tools** (`tools/`, a `Toolbox` with JSON-schema checking; each tool runs on a thread with a timeout, and errors go back to the model as one "Error: ..." line):

  | tool | actions | how |
  | :--- | :--- | :--- |
  | `volume` | get, set, up, down, mute, unmute | Core Audio `IAudioEndpointVolume` through ctypes COM vtables |
  | `media` | play_pause, next, previous, stop | media virtual keys |
  | `apps` | open, play_youtube, switch, minimize, maximize, close, list | open: settings pages (`ms-settings:`), folders (`shell:`), URLs (optional `browser`: Edge, Chrome, Firefox, Brave), then the Start menu app list (`Get-StartApps`, cached with 60 s refresh cooldown) by fuzzy name; `play_youtube` resolves and plays the top matching YouTube video directly; windows: `EnumWindows` matched by title or exe |
  | `clipboard` | read, write | Win32 clipboard (read capped at 1,500 characters) |
  | `web_search` | query, show | Wikipedia search + summary API; `show=true` opens a Google search in the browser for news, weather, prices |
  | `system` | battery, brightness, set_brightness, lock, sleep, restart, shut_down, cancel_shutdown | `GetSystemPowerStatus`, WMI, `LockWorkStation`, `shutdown.exe /t 30` (cancellable) |

  - Direct backend: native function calling (OpenAI-style `tools` and Anthropic `tool_use`), up to 5 tool rounds a turn; the last round offers no tools so the model has to answer. Tool rounds stay in history with the turn.
  - Hermes: with `"aadi"` in `[agent].toolsets`, the worker registers stand-ins in Hermes's registry. A call goes back to the brain as `call` and the brain answers `result`, so the tools always run in aadi-brain. Names Hermes already owns go in with an `aadi_` prefix (`aadi_web_search`).
  - Confirmation: sleep, restart and shut down ask "Should I restart the laptop? Anything unsaved in open apps could be lost." through the same spoken yes/no as Hermes's safety gate. In push-to-talk mode the brain sends `listen` after the question, so the user can answer without the key.
- **Rate limits.** A 429 with a short Retry-After (≤12 s) before any text was streamed: Aadi says "One moment, I'm being rate limited.", waits and retries (twice at most). Otherwise the turn ends with a spoken sentence ("I've hit the language model's rate limit. Please ask me again in about 20 seconds."; others for a bad key, a timeout, no connection). Errors are spoken outside the history.
- **Web search on this Groq key** (measured): Groq's built-in `browser_search` tool is rejected for these models (requests too large for 8K tokens/min), the `compound` models aren't available, and DuckDuckGo's HTML endpoint answers scripts with a bot challenge. So: Wikipedia for facts, a browser search for anything recent.

### 3.8 Acoustic Echo Cancellation & Echo Guard (built in Phases 6–7)
1. **WebRTC AEC3 in `aadi-core` (`rust/src/audio/aec.rs`):**
   - `Player` taps every mono sample leaving the speaker callback (speech, earcons and silence alike, and immediate zeros on `flush()`) into a lock-free reference ring buffer.
   - `EchoCanceller` resamples the speaker reference to 16 kHz and runs pure-Rust WebRTC AEC3 (`aec3` 0.4, 10 ms frames, high-pass filter on, spectral NS and AGC2 off so Silero VAD and Parakeet receive unwarped speech).
   - Auto-bypassed when the output device name indicates headphones/earbuds (`Headphones`, `Headset`, `Buds`, `AirPods`), and configured with AEC3's fast HMM transparent-mode classifier so wired headphones on a generic `"Speakers"` jack still pass near-end speech cleanly. Controlled by `[audio] aec = true` or `aadi-core serve --no-aec`.
2. **Transcript Echo Guard (`is_echo` in `voice/loop.py`):**
   - Second line of defense for residual room tail: hands-free utterances starting while Aadi's audio plays or within 0.8 s after it ends are dropped if ≥ 60% of their word pairs (or a single word) match Aadi's last 400 spoken words.

### 3.9 QA and Voice Metrics (built in Phase 6)
- **`aadi-brain qa run [names]`**: scripted conversations through the real aadi-core (virtual speaker, `--mic-feed`), Parakeet, Phonon and the configured backend. The "user" is Phonon's Harper voice (Aadi is Easton); clips are cached in `logs/qa/clips/`. Steps can wait for idle, for Aadi to be speaking (to talk over it) or for the mic to open. Each scenario has checks on the replies, timing budgets (first audio ≤ 2.5 s after end of speech, ≤ 5 s with a tool, speaker stopped ≤ 450 ms after being talked over) and on the heard text (STT of the recorded speaker output up to the cut vs the words committed to history). Writes `logs/qa/run-*/report.json` and the recordings.

  | scenario | what it checks |
  | :--- | :--- |
  | `answer` | one question, one spoken answer |
  | `follow_up` | a follow-up that only makes sense with the first answer |
  | `barge_in` | talk over a long answer: Aadi stops, history keeps what was heard, the new question is answered |
  | `push_to_talk` | speech with the key up is never heard; held and tapped key are |
  | `wake_word` | chatter ignored, "Hey Aadi, ..." answered, "Hey Aadi" alone opens the mic |
  | `tool` | a question that needs one of Aadi's Windows tools |

- **Results** (2026-12-04, Groq `openai/gpt-oss-20b`, times after the core's `speech_end`, which comes 600 ms after the last word):

  | backend | passed | first audio | barge-in | heard check |
  | :--- | :--- | :--- | :--- | :--- |
  | direct | 6 of 6 (`wake_word` after the fixes above) | median 626 ms over 9 plain turns (332–958 ms); 872 ms with the battery tool | speaker stopped 237 ms after the user started | history kept "...in the 1940s, built from"; the speaker had also played "vacuum" |
  | Hermes | 2 of 3 | 4,225 ms on the first turn after launch, then 594–1,177 ms; 15.9 s once (rate limit, 3.4) | 231 ms | history one word short of the recording, the same way |

  The heard-check word error (23–25%) is "1940s" vs "nineteen forties" plus that one word: the cursor rounds down, so history never claims more than was played. Hermes's first turn spends ~3.5 s inside Hermes before the request goes out (later turns ~0.5 s); a warm-up request would cost 2.8K of the 8K tokens a minute, so it isn't done.

- **`aadi-brain qa echo [--speaker NAME] [--mic NAME]`**: plays ~15 s of Aadi on the real speaker with the real mic open (half duplex, always on, `--record-mic`), then reports room level, level during playback, the correlation between what was played and what the mic heard (searched over a 3 s lag window, digital silence scored as no echo), would-be barge-ins (the VAD rerun with `--over-reply`) and what the mic transcribed after playback. It prints the speaker and its volume and waits 3 s before playing. Result on the laptop speakers at 14%: the mic array sent digital silence 92% of the time, no echo found, no barge-in would have fired. Louder volumes are untested.
- **`aadi-brain qa report [--days N] [--all]`**: `aadi-brain voice` appends one JSON line per turn, ignored utterance (noise, echo, not addressed), name-only wake, barge-in and error to `logs/voice-metrics.jsonl` (timings, counts and kinds; never what was said). The report summarizes real use: first audio with and without tools, first token, transcript time, interruptions, tools, wake word hits and misses, errors. Test sessions (scripted mic) are left out unless `--all`.
- **`pytest -m live`** (`tests/test_live.py`, ~3 min on the free tier): direct answer, direct tool call, a Hermes call to an Aadi tool through the proxy, the Hermes safety gate on a temp folder (`rm -rf` asked, denied, file still there), Hermes keeping only the heard words after a cut, and one spoken question end to end through aadi-core. Each test skips itself when its key, Hermes or the core is missing.

---

## 4. Repository Structure (as built; ☐ = planned)

```text
aadi - personal assistant/
├── config.toml                 # shared settings (no secrets)
├── .env.example                # copy to .env and add keys
├── docs/
│   ├── project overview.md
│   ├── architecture.md
│   └── progress.md
├── rust/                       # aadi-core
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs             # CLI: serve | vad FILE.wav | devices | meter | beep
│       ├── config.rs           # reads [audio] [vad] [ipc] [logging] [activation] [ui]
│       ├── engine.rs           # engine thread: mic -> VAD -> gate -> events, TTS -> speaker, barge-in, earcons
│       ├── activation.rs       # mic gate: push to talk / always on / wake word, mute, earcons, key scripts
│   │   ├── ui.rs               # tray icon + global hotkeys (own thread, Win32 message loop)
│   │   ├── levels.rs           # lock-free mic/TTS RMS meters for the notch
│   │   ├── notch/              # tao + wry WebView2 notch & settings windows, Win32 backdrop capture, TOML/.env editor
│   │   ├── server.rs           # WebSocket bridge (loopback only, browsers refused)
│       ├── vad.rs              # Silero VAD (ort) + utterance/barge-in segmenter
│       └── audio/
│           ├── mod.rs          # device picking by name
│           ├── devices.rs      # device listing
│           ├── capture.rs      # mic: level meter, MicInput ring, scripted WAV mic for tests
│           ├── playback.rs     # ring-buffer player: flush() + played_frames(); virtual output
│           ├── resample.rs     # streaming windowed-sinc resampler
│           └── aec.rs          # WebRTC AEC3 echo cancellation
│   └── ui/
│       ├── notch.html          # Liquid Glass dynamic notch (WebGL refraction shader, waveforms, orb, approval card)
│       └── settings.html       # Dark-Mica Settings window (Listening, Voice & audio, AI model, Notch)
└── python/                     # aadi-brain
    ├── pyproject.toml          # uv project, Python 3.12
    ├── src/aadi_brain/
    │   ├── cli.py              # aadi-brain doctor | chat | say | hear | voices | speech-bench | voice | tool | qa
    │   ├── config.py           # typed settings from config.toml + .env
    │   ├── log.py              # logging + Stopwatch latency marks
    │   ├── prompts.py          # persona (SOUL.md), voice rules, agent rules
    │   ├── llm/                # groq / openai / custom (openai_compat.py), anthropic_conn.py
    │   ├── core/context.py     # Conversation with heard-only history
    │   ├── agent/backends.py   # DirectBackend, HermesBackend (turn / commit / approvals)
    │   ├── agent/hermes_install.py  # finds Aadi's Hermes, its Python and version
    │   ├── agent/hermes_worker.py   # runs under Hermes's Python (stdio protocol, aadi tool stand-ins)
    │   ├── tools/__init__.py        # Tool, Toolbox, argument checks
    │   ├── tools/winapi.py          # ctypes: keys, windows, clipboard, power, Core Audio volume
    │   ├── tools/media.py           # volume, media
    │   ├── tools/desktop.py         # apps (open / windows), clipboard
    │   ├── tools/system.py          # battery, brightness, lock, sleep, restart, shut down
    │   ├── tools/web.py             # web_search (Wikipedia, browser search)
    │   ├── speech/stt_parakeet.py   # Parakeet STT (onnx-asr)
    │   ├── speech/tts_phonon.py     # Phonon TTS (ptts), async stream with early stop
    │   ├── speech/chunker.py        # LLM text -> speakable pieces
    │   ├── speech/audio.py          # WAV I/O, resampler, word error rate
    │   ├── speech/bench.py          # TTS -> STT round-trip benchmark
    │   ├── speech_cli.py            # aadi-brain say | hear | voices | speech-bench
    │   ├── voice/link.py            # WebSocket client + starting aadi-core
    │   ├── voice/loop.py            # voice loop: states, floor, barge-in, spoken approval, activation
    │   ├── voice/wake.py            # wake word matching on transcripts
    │   ├── voice/cursor.py          # spoken cursor: played samples -> heard words
    │   ├── voice/metrics.py         # logs/voice-metrics.jsonl + the qa report summary
    │   ├── voice/vad_model.py       # downloads + checks the Silero model
    │   ├── voice_cli.py             # aadi-brain voice
    │   ├── qa/clips.py              # the test user's voice (Phonon Harper), cached clips, speech onset
    │   ├── qa/scenarios.py          # scripted conversations and their checks
    │   ├── qa/runner.py             # drives aadi-core's fed mic, times turns, checks heard text
    │   ├── qa/echo.py               # speaker echo measurement
    │   └── qa_cli.py                # aadi-brain qa run | echo | report
    └── tests/                  # pytest; `-m slow` runs the real speech models, `-m live` the real services
```
