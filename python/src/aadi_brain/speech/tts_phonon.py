"""Text to speech with gradium/phonon-31m-en through ``ptts``.

Measured on the i7-12700H (4 threads, q8): first audio chunk 70-85 ms after the
first call, synthesis ~4x faster than real time, 80 ms chunks at 24 kHz.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterator

import numpy as np

from ..config import TTSSettings
from ..log import get_logger
from . import SpeechError

log = get_logger("tts")

# config.toml names -> ptts weight formats
QUANTS = {"q8": "q8_0", "q4k": "q4k"}

_DONE = object()


class PhononTTS:
    def __init__(self, settings: TTSSettings, *, lang: str = "en") -> None:
        try:
            import ptts
        except ImportError as exc:
            raise SpeechError("ptts is not installed (run `uv sync` in python/)") from exc
        # Sizes ptts's global thread pool; only the first call in a process counts.
        ptts.set_num_threads(settings.threads)
        conditions = {"duration_delta": settings.speed} if settings.speed else None
        try:
            self._tts = ptts.TTS(
                settings.model,
                quant=QUANTS[settings.quant],
                voice=settings.voice,
                lang=lang,
                conditions=conditions,
            )
        except Exception as exc:
            raise SpeechError(f"could not load Phonon ({settings.model}, voice {settings.voice!r}): {exc}") from exc
        self.voice = settings.voice
        self.sample_rate = int(self._tts.sample_rate)
        log.info("phonon loaded: voice=%s quant=%s rate=%d", self.voice, self._tts.quant, self.sample_rate)

    def warm_up(self) -> None:
        """The first synthesis pays ~250 ms of one-time setup; do it at startup."""
        self._tts.synth("Hi.")

    def synth(self, text: str) -> np.ndarray:
        return np.asarray(self._tts.synth(text), dtype=np.float32)

    def stream(self, text: str) -> Iterator[np.ndarray]:
        """Blocking chunk iterator. Closing it stops generation."""
        with self._tts.stream(text) as chunks:
            for chunk in chunks:
                yield np.asarray(chunk, dtype=np.float32)

    async def astream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Chunks as they are generated, without blocking the event loop.

        Closing this iterator (barge-in) stops generation: the worker thread
        notices after its current chunk and leaves the ptts stream, which
        stops ptts's own threads.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def put(item: object) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # event loop already closed
                pass

        def produce() -> None:
            try:
                with self._tts.stream(text) as chunks:
                    for chunk in chunks:
                        if stop.is_set():
                            break
                        put(np.asarray(chunk, dtype=np.float32))
            except Exception as exc:
                put(SpeechError(f"TTS failed: {exc}"))
            finally:
                put(_DONE)

        worker = threading.Thread(target=produce, name="phonon-tts", daemon=True)
        worker.start()
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()


def english_voices() -> list[dict[str, str | None]]:
    """Voices in Phonon's catalog that speak English (downloads only the catalog)."""
    import ptts

    return [v for v in ptts.catalog_voices() if str(v.get("language") or "").startswith("en")]
