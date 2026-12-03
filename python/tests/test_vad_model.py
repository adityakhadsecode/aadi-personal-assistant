"""The VAD model download: checksum enforced, nothing half-written left behind."""

import hashlib
import io

import pytest

from aadi_brain.config import Settings
from aadi_brain.voice import vad_model


def fake_urlopen(payload: bytes):
    def opener(url, timeout):
        assert url == vad_model.MODEL_URL
        return io.BytesIO(payload)

    return opener


def test_download_is_verified_and_saved(tmp_path, monkeypatch):
    payload = b"onnx bytes"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(vad_model, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(vad_model.urllib.request, "urlopen", fake_urlopen(payload))
    path = vad_model.ensure_vad_model(Settings())
    assert path == tmp_path / "aadi" / "models" / vad_model.MODEL_FILE
    assert path.read_bytes() == payload


def test_wrong_checksum_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(vad_model.urllib.request, "urlopen", fake_urlopen(b"tampered"))
    with pytest.raises(vad_model.VadModelError, match="checksum"):
        vad_model.ensure_vad_model(Settings())
    assert list((tmp_path / "aadi" / "models").iterdir()) == []


def test_a_custom_model_path_must_exist(tmp_path):
    settings = Settings()
    settings.vad.model = str(tmp_path / "missing.onnx")
    with pytest.raises(vad_model.VadModelError, match="missing"):
        vad_model.ensure_vad_model(settings)
