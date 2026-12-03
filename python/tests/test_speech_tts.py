"""PhononTTS's async stream against a fake ptts: chunks flow, and closing the
stream early (barge-in) stops generation."""

import asyncio
import sys
import threading
import time
import types
from contextlib import aclosing

import numpy as np
import pytest

from aadi_brain.config import TTSSettings
from aadi_brain.speech import SpeechError


class FakeStream:
    def __init__(self, owner, text):
        self.owner, self.text, self.produced = owner, text, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.owner.closed.set()
        return False

    def __iter__(self):
        return self

    def __next__(self):
        if self.text == "explode" and self.produced == 1:
            raise RuntimeError("decoder blew up")
        if self.produced >= 50:
            raise StopIteration
        time.sleep(0.02)  # 20 ms per 80 ms chunk, like the real model
        self.produced += 1
        self.owner.produced = self.produced
        return np.full(1920, self.produced, dtype=np.float32)


class FakeTTS:
    instances: list["FakeTTS"] = []

    def __init__(self, model=None, *, quant=None, voice=None, lang=None, conditions=None):
        self.args = dict(model=model, quant=quant, voice=voice, lang=lang, conditions=conditions)
        self.sample_rate, self.quant = 24000, quant
        self.closed = threading.Event()
        self.produced = 0
        FakeTTS.instances.append(self)

    def stream(self, text):
        self.closed.clear()
        return FakeStream(self, text)


@pytest.fixture
def tts(monkeypatch):
    fake = types.SimpleNamespace(TTS=FakeTTS, set_num_threads=lambda n: None)
    monkeypatch.setitem(sys.modules, "ptts", fake)
    from aadi_brain.speech.tts_phonon import PhononTTS

    return PhononTTS(TTSSettings(speed=-0.5))


def test_settings_map_to_ptts(tts):
    args = FakeTTS.instances[-1].args
    assert args["quant"] == "q8_0" and args["voice"] == "Easton" and args["lang"] == "en"
    assert args["conditions"] == {"duration_delta": -0.5}


def test_closing_the_stream_stops_generation(tts):
    async def main():
        got = []
        async with aclosing(tts.astream("hello")) as chunks:
            async for chunk in chunks:
                got.append(int(chunk[0]))
                if len(got) == 3:
                    break
        stopped = await asyncio.to_thread(FakeTTS.instances[-1].closed.wait, 1.0)
        return got, stopped

    got, stopped = asyncio.run(main())
    assert got == [1, 2, 3]
    assert stopped, "the ptts stream was not left after the consumer stopped"
    assert FakeTTS.instances[-1].produced <= 5  # at most a chunk or two past the cut


def test_full_stream_and_errors(tts):
    async def main():
        whole = [c async for c in tts.astream("hello")]
        with pytest.raises(SpeechError, match="decoder blew up"):
            async for _ in tts.astream("explode"):
                pass
        return whole

    assert len(asyncio.run(main())) == 50
