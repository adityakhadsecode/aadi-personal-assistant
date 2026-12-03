# Aadi — Project Overview

## 1. Vision
**Aadi** is a local-first, voice-controlled personal AI assistant designed to control your Windows laptop and act as a fast, natural daily helper. Instead of relying on expensive cloud speech APIs or rigid command scripts, Aadi combines **local neural speech models**, **Groq's ultra-fast LLM inference**, and **Hermes Agent's autonomous tool-use and self-improving skill system**.

Aadi's defining interaction model is **Real-Time Voice Barge-In with Context Preservation**: you can speak naturally, interrupt Aadi mid-sentence at any time, redirect the task, or ask a follow-up—and Aadi will immediately stop talking while remembering *exactly* what it had already said vs. what was cut off.

---

## 2. Core Pillars

1. **Autonomous Laptop Control (Hermes Agent Backend)**
   - Powered by [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) running locally on Windows.
   - Executes OS tasks (launching apps, managing files, running PowerShell commands, automating workflows) and learns reusable skills and persistent preferences over time.
   - Includes safety guardrails for destructive or high-impact system actions.

2. **Ultra-Fast Reasoning on Free Tier (Groq Console)**
   - Uses the **Groq Console free-tier API** as the LLM driver.
   - Groq's low Time-to-First-Token (TTFT) keeps voice conversations snappy and responsive while keeping inference cost at zero.

3. **Private, Local Speech Pipeline**
   - **Speech-to-Text (STT):** [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (~600M parameters, Fast-Conformer + TDT) for high-accuracy, low-latency local transcription.
   - **Text-to-Speech (TTS):** [`gradium/phonon-31m-en`](https://huggingface.co/gradium/phonon-31m-en) (~31M parameters, Apache 2.0) for lightweight, streaming 24 kHz English voice synthesis directly on the laptop.

4. **Real-Time Voice Barge-In & Context Preservation**
   - Continuous Voice Activity Detection (VAD) + Acoustic Echo Cancellation (AEC) allows natural interruption while Aadi is speaking.
   - Tracks a **spoken-word cursor** so that when interrupted, only what the user actually heard is committed as spoken context, preventing hallucinated history or lost conversation threads.

---

## 3. Target Use Cases
- **System & App Control:** *"Aadi, open VS Code in my projects folder and start the dev server."*
- **File & Productivity Help:** *"Find the PDF I downloaded today and summarize it."*
- **Natural Conversational Assistance:** Asking questions, brainstorming, or debugging out loud—and cutting Aadi off mid-explanation with *"Wait, skip that part, just give me the command."*
- **Multi-Step Workflows:** Combining shell commands, web lookups, and persistent memory across sessions.

---

## 4. Key Constraints & Design Goals
- **Latency:** Target sub-second turn-around from end-of-speech to first TTS audio chunk, and <150 ms stop-speaking reaction on barge-in.
- **Cost:** $0/month runtime using local STT/TTS and Groq free-tier API.
- **Rate-Limit Resilience:** Smart prompt sizing, concise voice-optimized responses, and graceful handling of Groq free-tier RPM/TPM limits.
- **Safety:** Explicit confirmation prompts before deleting files, modifying system settings, or running risky commands.
