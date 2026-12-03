import numpy as np
import pytest

from aadi_brain.speech.audio import read_wav, resample, word_error_rate, write_wav


def test_wav_round_trip(tmp_path):
    pcm = (np.sin(np.linspace(0, 200, 4800)) * 0.5).astype(np.float32)
    write_wav(tmp_path / "a.wav", pcm, 24000)
    back, rate = read_wav(tmp_path / "a.wav")
    assert rate == 24000
    assert np.max(np.abs(back - pcm)) < 1e-3


@pytest.mark.parametrize("src, dst", [(24000, 16000), (48000, 16000), (16000, 48000)])
def test_resample_keeps_speech_band_and_length(src, dst):
    t = np.arange(src) / src
    tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    out = resample(tone, src, dst)
    assert len(out) == dst
    rms = np.sqrt(np.mean(out[dst // 10 : -dst // 10] ** 2))
    assert abs(rms - np.sqrt(0.5)) < 0.02


def test_resample_removes_what_the_new_rate_cannot_hold():
    t = np.arange(24000) / 24000
    out = resample(np.sin(2 * np.pi * 10000 * t).astype(np.float32), 24000, 16000)
    assert np.sqrt(np.mean(out[2000:-2000] ** 2)) < 0.01


def test_word_error_rate():
    assert word_error_rate("Your battery is at 84%", "your battery is at 84 percent") == 0.0
    assert word_error_rate("open the file now", "open file now") == 0.25
    assert word_error_rate("", "") == 0.0
