from pathlib import Path

import pytest

from aadi_brain.config import ConfigError, find_config, load_settings

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config.toml"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_repo_config_is_valid():
    settings = load_settings(REPO_CONFIG, load_env=False)
    assert settings.llm.provider == "groq"
    assert settings.llm.groq.model == "openai/gpt-oss-20b"
    assert settings.llm.groq.reasoning_effort == "low"
    assert settings.provider_settings() is settings.llm.groq
    assert settings.config_path == REPO_CONFIG
    assert settings.log_dir == REPO_CONFIG.parent / "logs"


def test_empty_file_gives_defaults(tmp_path):
    settings = load_settings(write(tmp_path, ""), load_env=False)
    assert settings.llm.provider == "groq"
    assert settings.speech.stt.model == "nemo-parakeet-tdt-0.6b-v3"
    assert settings.speech.tts.model == "hf://gradium/phonon-31m-en"
    assert settings.activation.mode == "push_to_talk"


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match=r"llm\.providr"):
        load_settings(write(tmp_path, '[llm]\nprovidr = "groq"\n'), load_env=False)


def test_bad_provider_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match=r"llm\.provider"):
        load_settings(write(tmp_path, '[llm]\nprovider = "gemini"\n'), load_env=False)


def test_invalid_toml_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_settings(write(tmp_path, "[llm\n"), load_env=False)


def test_env_file_loads_but_shell_wins(tmp_path, monkeypatch):
    path = write(tmp_path, "")
    (tmp_path / ".env").write_text("AADI_TEST_A=from_file\nAADI_TEST_B=from_file\n", encoding="utf-8")
    monkeypatch.delenv("AADI_TEST_A", raising=False)
    monkeypatch.setenv("AADI_TEST_B", "from_shell")
    load_settings(path)
    import os

    assert os.environ["AADI_TEST_A"] == "from_file"
    assert os.environ["AADI_TEST_B"] == "from_shell"
    monkeypatch.delenv("AADI_TEST_A")


def test_find_config_uses_env_var(tmp_path, monkeypatch):
    path = write(tmp_path, "")
    monkeypatch.setenv("AADI_CONFIG", str(path))
    assert find_config() == path.resolve()


def test_find_config_env_var_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AADI_CONFIG", str(tmp_path / "nope.toml"))
    with pytest.raises(ConfigError, match="missing file"):
        find_config()
