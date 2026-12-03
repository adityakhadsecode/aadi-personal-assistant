"""Real Phonon + Parakeet. Slow (loads ~1 GB of models): uv run pytest -m slow"""

import asyncio
import time
from contextlib import aclosing

import pytest

from aadi_brain.config import Settings
from aadi_brain.speech.audio import resample, word_error_rate

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def models():
    from aadi_brain.speech.stt_parakeet import ParakeetSTT
    from aadi_brain.speech.tts_phonon import PhononTTS

    settings = Settings()
    tts, stt = PhononTTS(settings.speech.tts), ParakeetSTT(settings.speech.stt)
    tts.warm_up()
    stt.warm_up()
    return tts, stt


def test_round_trip_keeps_the_words(models):
    tts, stt = models
    text = "There are 458 files in your Downloads folder."
    audio = tts.synth(text)
    heard = stt.transcribe(resample(audio, tts.sample_rate, 16000), 16000)
    assert word_error_rate(text, heard) <= 0.2, heard


def test_barge_in_stops_phonon_quickly(models):
    tts, _ = models
    long_text = " ".join(["This sentence keeps going so there is plenty left to cut."] * 6)

    async def main():
        async with aclosing(tts.astream(long_text)) as chunks:
            n = 0
            async for _ in chunks:
                n += 1
                if n == 3:
                    cut = time.perf_counter()
                    break
        # the next utterance must start right away, not wait for the old one
        first = None
        async for _ in tts.astream("Okay."):
            first = time.perf_counter() - cut
            break
        return first

    first = asyncio.run(main())
    assert first is not None and first < 0.5, f"next speech started {first:.2f}s after the cut"


def test_silence_and_tiny_clips_give_no_text(models):
    import numpy as np

    _, stt = models
    assert stt.transcribe(np.zeros(800, dtype=np.float32)) == ""
    assert stt.transcribe(np.zeros(16000, dtype=np.float32)).strip(" .") == ""
