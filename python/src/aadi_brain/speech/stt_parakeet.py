"""Speech to text with nvidia/parakeet-tdt-0.6b-v3 through ``onnx-asr``.

Measured on the i7-12700H (int8, CPU, 6 threads, next to Phonon in one
process): ~400-650 ms for 2.4-4.1 s of speech once warm, word error rate ~5%
on Phonon's own voice. onnxruntime's default thread count (every logical core)
was 3-5x slower, and the first call after loading pays ~1 s of setup.
"""

from __future__ import annotations

import asyncio

import numpy as np

from ..config import STTSettings
from ..log import get_logger
from . import SpeechError

log = get_logger("stt")

PROVIDERS = {
    "cpu": ("CPUExecutionProvider", None),
    "openvino": ("OpenVINOExecutionProvider", "onnxruntime-openvino"),
    "directml": ("DmlExecutionProvider", "onnxruntime-directml"),
}

# Supported onnx-asr models that auto-download from Hugging Face on first use.
STT_MODELS: list[dict[str, str]] = [
    {"id": "nemo-parakeet-tdt-0.6b-v3", "label": "Parakeet TDT 0.6B v3", "detail": "Multilingual, fast & accurate (recommended)"},
    {"id": "nemo-parakeet-tdt-0.6b-v2", "label": "Parakeet TDT 0.6B v2", "detail": "English, fast & accurate"},
    {"id": "nemo-parakeet-ctc-0.6b", "label": "Parakeet CTC 0.6B", "detail": "English, fastest"},
    {"id": "nemo-parakeet-rnnt-0.6b", "label": "Parakeet RNNT 0.6B", "detail": "English"},
    {"id": "nemo-canary-1b-v2", "label": "Canary 1B v2", "detail": "Multilingual, high accuracy"},
    {"id": "whisper-base", "label": "Whisper Base", "detail": "Compact, multilingual"},
    {"id": "gigaam-multilingual-ctc", "label": "GigaAM Multilingual CTC", "detail": "Multilingual"},
]

# onnx-asr resamples these rates itself.
SAMPLE_RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000)
MIN_SECONDS = 0.1


class ParakeetSTT:
    def __init__(self, settings: STTSettings) -> None:
        try:
            import onnx_asr
            import onnxruntime as ort
        except ImportError as exc:
            raise SpeechError("onnx-asr is not installed (run `uv sync` in python/)") from exc

        provider, package = PROVIDERS[settings.provider]
        if provider not in ort.get_available_providers():
            raise SpeechError(
                f"STT provider {settings.provider!r} needs the {package} package in place of onnxruntime "
                f"(available here: {', '.join(ort.get_available_providers())})."
            )
        providers = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings.threads
        # onnxruntime threads busy-wait for more work after each call, which
        # starved Phonon (first audio 70 -> 370 ms). Spin during a call, stop
        # right after: measured best for both models (STT ~485 ms vs ~600 ms
        # with spinning off).
        options.add_session_config_entry("session.force_spinning_stop", "1")
        quantization = None if settings.quantization == "none" else settings.quantization
        try:
            self._asr = onnx_asr.load_model(
                settings.model, quantization=quantization, sess_options=options, providers=providers
            )
        except Exception as first_exc:
            # Some Hugging Face models don't ship an int8 ONNX variant: fall back to default weights.
            if quantization is not None:
                log.info("retrying %s without %s quantization (%s)", settings.model, quantization, first_exc)
                try:
                    self._asr = onnx_asr.load_model(
                        settings.model, quantization=None, sess_options=options, providers=providers
                    )
                except Exception as exc:
                    raise SpeechError(f"could not load {settings.model}: {exc}") from exc
            else:
                raise SpeechError(f"could not load {settings.model}: {first_exc}") from first_exc
        self.model = settings.model
        log.info("parakeet loaded: %s %s on %s, %d threads", settings.model, settings.quantization, provider, settings.threads)

    def warm_up(self) -> None:
        """Run once on quiet noise so the first real utterance is fast."""
        rng = np.random.default_rng(0)
        self.transcribe((rng.standard_normal(16000 * 2) * 1e-3).astype(np.float32))

    def transcribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> str:
        """Mono float32 PCM (-1..1) to text. Too-short clips give ""."""
        if sample_rate not in SAMPLE_RATES:
            raise SpeechError(f"unsupported sample rate {sample_rate} (use one of {SAMPLE_RATES})")
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if len(pcm) < sample_rate * MIN_SECONDS:
            return ""
        try:
            return str(self._asr.recognize(pcm, sample_rate=sample_rate)).strip()
        except Exception as exc:
            raise SpeechError(f"transcription failed: {exc}") from exc

    async def atranscribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> str:
        return await asyncio.to_thread(self.transcribe, pcm, sample_rate)
