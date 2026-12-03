# Aadi — System Architecture

## 1. High-Level Architecture (Rust + Python Hybrid)

Aadi pairs a **Rust real-time audio engine** with a **Python sidecar** for speech, context and the agent. They talk over a local IPC bridge (WebSocket: JSON control messages + binary PCM frames).

1. **Rust Audio & Barge-In Core (`aadi-core`)**: lock-free full-duplex mic/speaker I/O (`cpal` + `ringbuf`), Silero VAD (`ort`), barge-in controller (playback flush in one device period, measured 5–10 ms), hotkeys/tray, and later AEC.
2. **Local Speech Layer (`aadi-brain`)**: `nvidia/parakeet-tdt-0.6b-v3` STT (via `onnx-asr`) + `gradium/phonon-31m-en` streaming TTS (via `ptts`).
3. **Orchestration & Context Layer (`aadi-brain`)**: turn state machine + spoken-cursor context preservation.
4. **Agent & Execution Layer**: `NousResearch/hermes-agent` running in its own Python, plus the LLM connectors (`groq` default, `openai`, `anthropic`, `custom`) and Windows tools.

```mermaid
flowchart TD
    subgraph Rust["Rust Core (aadi-core) — Real-Time Audio"]
        Mic["Microphone (cpal, device rate)"] --> AEC["AEC (Phase 4b)"]
        SpkRef["Speaker Reference"] --> AEC
        AEC --> VAD["Silero VAD (ort) & Barge-In Detector"]
        VAD -- "Speech Start (while TTS active)" --> BargeIn["Barge-In Controller"]
        BargeIn -- "1. Flush Ring Buffer" --> Playback["Playback Ring Buffer (cpal)"]
        Playback --> Spk["Speakers / Headphones"]
    end

    VAD -- "PCM Speech Segment (16 kHz)" --> IPC["Local IPC Bridge (WebSocket)"]
    BargeIn -- "2. Interrupt + Played Frame Count" --> IPC

    subgraph Python["Python Sidecar (aadi-brain) — Speech & Context"]
        IPC --> STT["STT: parakeet-tdt-0.6b-v3 (onnx-asr, int8)"]
        STT -- "User Transcript" --> Ctx["Context & Turn Manager (Spoken Cursor)"]
        IPC -- "Interrupt + Played Cursor" --> Ctx
        Ctx --> Agent["Agent Backend (direct LLM or Hermes worker)"]
        Agent -- "Streaming Tokens" --> Chunker["Sentence / Clause Chunker"]
        Chunker --> TTS["TTS: phonon-31m-en (ptts, 24 kHz)"]
    end

    subgraph Hermes["Aadi's Hermes Agent v0.23.6 (own Python 3.14, own HERMES_HOME)"]
        Worker["aadi worker: run_agent.AIAgent"] <--> LLM["LLM Connectors (Groq / OpenAI / Anthropic / Custom)"]
        Worker <--> Tools["Tools: terminal (Git Bash), memory; skills optional"]
    end

    Agent <-- "stdio JSON lines: run / delta / tool / approve / interrupt / heard" --> Worker
    TTS -- "Streaming PCM Chunks" --> IPC
    IPC --> Playback
```

---

## 2. Tech Stack

| Layer | Component / Model | Role & Notes |
| :--- | :--- | :--- |
| **Audio & Barge-In Core** | **Rust 2024** (`cpal` 0.18, `ringbuf` 0.6; later `ort`, `tokio`) | GIL-free full-duplex audio, VAD, instant playback flush, hotkeys/tray |
| **Sidecar** | **Python 3.12** via `uv` (`asyncio`) | Speech models, context, LLM connectors, Hermes bridge |
| **Target Hardware** | Intel i7-12700H + Iris Xe iGPU, no NVIDIA GPU | CPU first; OpenVINO / DirectML as options |
| **Agent Backend** | [`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent) v0.23.6, Aadi's own install at `%LOCALAPPDATA%\aadi\hermes` (also its `HERMES_HOME`) | Tool calling, memory, skills. Native Windows. Uses its bundled Python 3.14 (`tools\python-*`), so aadi-brain never imports it directly |
| **LLM Provider** | **Groq** (default `openai/gpt-oss-20b`, low reasoning effort; `llama-3.1-8b-instant` is enterprise-only now) | Connectors: `groq`, `openai`, `anthropic`, `custom` (any OpenAI-compatible URL). SDKs: `openai` 3.x, `anthropic` 2.x (both on `httpx2`) |
| **Speech-to-Text** | [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) through [`onnx-asr`](https://github.com/istupakov/onnx-asr) | `load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")`, takes float32 numpy arrays (8–48 kHz, resampled inside). CPU with 6 threads; DirectML was ~6x slower and OpenVINO fails on this model |
| **Text-to-Speech** | [`gradium/phonon-31m-en`](https://huggingface.co/gradium/phonon-31m-en) through [`ptts`](https://pypi.org/project/ptts/) | Rust runtime, GGUF `q8`/`q4k`, abi3 Windows wheel (needs AVX2, the 12700H has it). `tts.stream()` yields 80 ms float32 chunks at 24 kHz; leaving the `with` block stops generation (barge-in). 102 catalog voices (37 English), Apache 2.0. `speed` maps to the model's `duration_delta` condition |
| **VAD & Activation** | Silero VAD (ONNX) + activation mode | `push_to_talk` (default), `always_on`, `wake_word` ("Hey Aadi") |
| **AEC** | WebRTC AEC in Rust (added after headset barge-in works) | Lets barge-in work on open laptop speakers |
| **OS Control** | Hermes `terminal` tool (Git Bash; PowerShell via `powershell.exe -Command`) + later custom skills | Every command Hermes flags as dangerous waits for the user's yes |

### Corrections from the first draft
- **STT runtime:** `pytorch_cpu` (NeMo) is dropped. NeMo is heavy and awkward on Windows, and `onnx-asr` covers Parakeet v3 directly. The setting is now `quantization` + `provider`.
- **TTS runtime:** `ptts` *is* the GGUF runtime, so the old `cpu` / `gguf` switch became `quant = "q8" | "q4k"`.
- **Python version:** 3.12 for aadi-brain (best wheel coverage for onnxruntime/OpenVINO). Hermes runs on its own bundled Python.
- **Terminal shell:** on Windows, Hermes's terminal tool runs **bash (Git Bash)**, not PowerShell. Aadi's rules tell the model to call `powershell.exe -NoProfile -Command "..."` for Windows-only things.

---

## 3. Core Subsystem Details

### 3.1 Real-Time Voice Barge-In with Context Preservation
Aadi runs a state machine: `IDLE` → `LISTENING` → `THINKING` → `SPEAKING`, plus an `INTERRUPTED` transition.

1. **Continuous listening and echo filtering**
   - The mic stays open during `SPEAKING`.
   - AEC subtracts Aadi's own output from the mic so Aadi does not interrupt itself (Phase 4b; headset first).
   - Sustained speech of `vad.barge_in_min_speech_ms` (default 200 ms) is required, so clicks and coughs don't count.

2. **Interruption**
   - Rust flushes the playback ring buffer. *Built and measured:* `Player::flush()` sets an atomic flag, the audio callback clears the ring on its next tick: 5–10 ms on the Realtek speakers.
   - Python leaves the `ptts` stream (stops TTS) and closes the agent turn (`aclosing`). Direct mode closes the HTTP stream; Hermes mode sends `interrupt`, and the worker calls `AIAgent.hard_interrupt()` and denies any approval still waiting.

3. **Context preservation (spoken cursor)**
   - Rust counts frames that actually reached the device (`Player::played_frames()`, silence not counted).
   - Python maps played frames back to text, using the audio length of each TTS chunk.
   - History keeps only what the user heard. The cut-off assistant turn ends with an em dash (`—`), and the system prompt says one line about what that means. An em dash costs one token and the model won't copy it into replies, which a bracketed marker like `[Interrupted]` risks.
   - If the user cut in before hearing anything, the assistant turn is dropped.
   - *Built:* `core/context.py` (`Conversation`), already used by text chat, where Ctrl+C is the barge-in and "heard" = "printed".
   - Hermes mode: aadi-brain sends `heard`; the worker drops the cut-off reply from its history and appends the heard part + `—`. Completed tool calls stay. *Measured on real Hermes:* a count cut after "seven," was repeated back exactly on the next turn.

### 3.2 Local Speech Pipeline (built in Phase 3, CPU)
- **STT** (`speech/stt_parakeet.py`): VAD-segmented speech (with `vad.preroll_ms` pre-roll) → `ParakeetSTT.transcribe(pcm, 16000)`. int8 ONNX on the CPU, 6 threads.
- **TTS** (`speech/tts_phonon.py`): `PhononTTS.astream(text)` runs ptts on a worker thread and yields 80 ms chunks; closing it (barge-in) stops generation within one chunk. Chunks will be resampled 24 kHz → device rate in aadi-core.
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
- **Not yet:** partial transcription while the user is still speaking (would hide most of the STT time); a spoken-cursor map from played frames to chunk text (Phase 4).

### 3.3 Hermes Agent Integration (built in Phase 2)
- **Aadi's own Hermes.** The only Hermes on the laptop is Aadi's: v0.23.6 at `%LOCALAPPDATA%\aadi\hermes`, which is also its `HERMES_HOME` (memory, skills, sessions, `SOUL.md`). The user env var `HERMES_HOME` points there, so the `hermes` command manages Aadi too. aadi-brain writes Aadi's identity into `SOUL.md` on first start (only over the stock Hermes text, never over edits).
- **Worker.** aadi-brain starts `agent/hermes_worker.py` under Hermes's bundled Python (cwd = Hermes source dir) and talks JSON lines over stdio:
  - in: `run`, `interrupt`, `heard`, `approval`, `reset`, `shutdown`
  - out: `ready`, `delta`, `tool` (start/done), `approve`, `final` (with token usage), `error`, `fatal`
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
- Ways up when needed: hide unneeded bundled skills with `skills.disabled` in Aadi's `config.yaml` before enabling `skills`; route small talk through the direct backend (~300 tokens) and only actions through Hermes; or a paid Groq tier.

### 3.5 Safety Gate (built)
- Embedded without an interactive user, Hermes **auto-approves** dangerous commands (verified: an `rm -rf` ran). Its `approvals.unattended_mode: deny` only covers cron/webhook/`-q` contexts.
- So the worker marks itself interactive and registers an approver on each turn thread. A flagged command (Hermes's dangerous-pattern list: recursive delete, process kill, registry, ...) becomes an `approve` event; aadi-brain asks the user and answers `approval`. Text chat prints `allow? [y/N]`; the voice loop will ask out loud.
- Anything but a clear yes is a no: "n", silence for 120 s, a barge-in during the question, an EOF. Verified on real Hermes: denied `rm -rf` → Hermes logged "BLOCKED: User denied this command".
- Aadi's rules also tell the model to say what it will do and wait for a yes before deleting, killing, uninstalling or changing settings, so the user hears the plan before the gate.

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
│       ├── main.rs             # CLI: devices | meter | beep (+ flush test)
│       ├── config.rs           # reads [audio] [vad] [ipc] [logging]
│       ├── audio/
│       │   ├── mod.rs          # device picking by name
│       │   ├── devices.rs      # device listing
│       │   ├── capture.rs      # mic stream (level now, VAD feed later)
│       │   ├── playback.rs     # ring-buffer player: flush() + played_frames()
│       │   ├── vad.rs          # ☐ Silero VAD + barge-in detector
│       │   └── aec.rs          # ☐ echo cancellation
│       └── ipc.rs              # ☐ WebSocket bridge to aadi-brain
└── python/                     # aadi-brain
    ├── pyproject.toml          # uv project, Python 3.12
    ├── src/aadi_brain/
    │   ├── cli.py              # aadi-brain doctor | chat
    │   ├── config.py           # typed settings from config.toml + .env
    │   ├── log.py              # logging + Stopwatch latency marks
    │   ├── prompts.py          # persona (SOUL.md), voice rules, agent rules
    │   ├── llm/                # groq / openai / custom (openai_compat.py), anthropic_conn.py
    │   ├── core/context.py     # Conversation with heard-only history
    │   ├── core/state.py       # ☐ IDLE/LISTENING/THINKING/SPEAKING
    │   ├── agent/backends.py   # DirectBackend, HermesBackend (turn / commit / approvals)
    │   ├── agent/hermes_install.py  # finds Aadi's Hermes, its Python and version
    │   ├── agent/hermes_worker.py   # runs under Hermes's Python (stdio protocol)
    │   ├── speech/stt_parakeet.py   # Parakeet STT (onnx-asr)
    │   ├── speech/tts_phonon.py     # Phonon TTS (ptts), async stream with early stop
    │   ├── speech/chunker.py        # LLM text -> speakable pieces
    │   ├── speech/audio.py          # WAV I/O, resampler, word error rate
    │   ├── speech/bench.py          # TTS -> STT round-trip benchmark
    │   └── speech_cli.py            # aadi-brain say | hear | voices | speech-bench
    └── tests/                  # pytest; `-m slow` runs the real speech models
```
