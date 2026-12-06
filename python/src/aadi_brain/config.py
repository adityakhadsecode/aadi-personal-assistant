"""Settings for aadi-brain.

All non-secret settings live in ``config.toml`` at the repo root (shared with
aadi-core). API keys live in ``.env`` next to it and are read from the process
environment, so a real environment variable always wins over ``.env``.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

CONFIG_FILENAME = "config.toml"
ENV_FILENAME = ".env"

ProviderName = Literal["groq", "openai", "anthropic", "custom"]


class ConfigError(Exception):
    """The configuration is missing, unreadable or invalid."""


class _Section(BaseModel):
    # Unknown keys are almost always typos, so reject them loudly.
    model_config = ConfigDict(extra="forbid")


class AssistantSettings(_Section):
    name: str = "Aadi"
    max_history_turns: int = Field(12, ge=1, le=100)


class OpenAICompatProvider(_Section):
    model: str = ""
    base_url: str
    api_key_env: str
    temperature: float | None = Field(None, ge=0, le=2)
    # Only for reasoning models (gpt-oss, o-series, gpt-5); unset = omit.
    reasoning_effort: Literal["low", "medium", "high"] | None = None


class AnthropicProvider(_Section):
    model: str = "claude-haiku-5-5"
    api_key_env: str = "ANTHROPIC_API_KEY"
    temperature: float | None = Field(None, ge=0, le=1)


class LLMSettings(_Section):
    provider: ProviderName = "groq"
    max_output_tokens: int = Field(1024, ge=16, le=32_000)
    request_timeout_s: float = Field(30, gt=0)
    groq: OpenAICompatProvider = Field(
        default_factory=lambda: OpenAICompatProvider(
            model="openai/gpt-oss-20b",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            temperature=0.6,
            reasoning_effort="low",
        )
    )
    openai: OpenAICompatProvider = Field(
        default_factory=lambda: OpenAICompatProvider(
            model="gpt-5-mini",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
        )
    )
    anthropic: AnthropicProvider = Field(default_factory=AnthropicProvider)
    custom: OpenAICompatProvider = Field(
        default_factory=lambda: OpenAICompatProvider(
            base_url="http://127.0.0.1:11434/v1",
            api_key_env="CUSTOM_LLM_API_KEY",
            temperature=0.6,
        )
    )


class AgentSettings(_Section):
    backend: Literal["direct", "hermes"] = "direct"
    # Aadi's own Hermes install + memory/skills. Empty = %LOCALAPPDATA%\aadi\hermes
    hermes_home: str = ""
    # Every toolset adds tool schemas to every request; keep this short on Groq's free tier.
    toolsets: list[str] = Field(default_factory=lambda: ["terminal", "memory"])
    max_iterations: int = Field(12, ge=1, le=200)
    startup_timeout_s: float = Field(180, gt=0)


class STTSettings(_Section):
    model: str = "nemo-parakeet-tdt-0.6b-v3"
    quantization: Literal["int8", "none"] = "int8"
    provider: Literal["cpu", "openvino", "directml"] = "cpu"
    # onnxruntime's default (every logical core) is 3-5x slower on this hybrid CPU.
    threads: int = Field(6, ge=1, le=64)


class TTSSettings(_Section):
    model: str = "hf://gradium/phonon-31m-en"
    voice: str = "Easton"
    quant: Literal["q8", "q4k"] = "q8"
    threads: int = Field(4, ge=1, le=64)
    speed: float = Field(0.0, ge=-1, le=1)


class SpeechSettings(_Section):
    stt: STTSettings = Field(default_factory=STTSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)


class AudioSettings(_Section):
    input_device: str = ""
    output_device: str = ""
    mic_sample_rate: int = Field(16_000, ge=8_000, le=96_000)
    tts_sample_rate: int = Field(24_000, ge=8_000, le=96_000)
    aec: bool = True


class VadSettings(_Section):
    # Silero VAD runs in aadi-core; empty = %LOCALAPPDATA%\aadi\models\silero_vad_v6.2.3.onnx
    model: str = ""
    threshold: float = Field(0.5, gt=0, lt=1)
    min_speech_ms: int = Field(100, ge=32, le=2_000)
    barge_in: bool = True
    barge_in_min_speech_ms: int = Field(200, ge=32, le=2_000)
    end_of_turn_silence_ms: int = Field(600, ge=100, le=5_000)
    preroll_ms: int = Field(300, ge=0, le=2_000)
    max_utterance_s: int = Field(30, ge=2, le=300)


ActivationMode = Literal["push_to_talk", "always_on", "wake_word"]


class ActivationSettings(_Section):
    mode: ActivationMode = "push_to_talk"
    # Tap = one request, hold = talk until released; also stops Aadi mid-reply.
    hotkey: str = "ctrl+alt+a"
    # Pauses hands-free listening; "" = no key.
    mute_hotkey: str = "ctrl+alt+m"
    wake_word: str = "hey aadi"
    listen_timeout_s: float = Field(8, ge=1, le=120)
    sounds: bool = True


class UiSettings(_Section):
    tray: bool = True
    # The glass notch at the top of the screen (drawn by aadi-core).
    notch: bool = True
    # "refract": real refraction of the screen behind it (hidden from screenshots);
    # "frosted": smoked glass, no screen capture.
    glass: Literal["refract", "frosted"] = "refract"


ToolName = Literal["volume", "media", "apps", "clipboard", "web_search", "system"]


class ToolsSettings(_Section):
    # Aadi's own Windows tools; the direct backend sends them with every request.
    enabled: list[ToolName] = Field(
        default_factory=lambda: ["volume", "media", "apps", "clipboard", "web_search", "system"]
    )


class IpcSettings(_Section):
    host: str = "127.0.0.1"
    port: int = Field(8765, ge=1, le=65_535)


class LoggingSettings(_Section):
    level: Literal["debug", "info", "warning", "error"] = "info"
    dir: str = "logs"


class Settings(_Section):
    assistant: AssistantSettings = Field(default_factory=AssistantSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    speech: SpeechSettings = Field(default_factory=SpeechSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    vad: VadSettings = Field(default_factory=VadSettings)
    activation: ActivationSettings = Field(default_factory=ActivationSettings)
    ui: UiSettings = Field(default_factory=UiSettings)
    tools: ToolsSettings = Field(default_factory=ToolsSettings)
    ipc: IpcSettings = Field(default_factory=IpcSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    _config_path: Path | None = PrivateAttr(default=None)

    @property
    def config_path(self) -> Path | None:
        return self._config_path

    @property
    def root_dir(self) -> Path:
        """Folder holding config.toml; relative paths in settings resolve here."""
        return self._config_path.parent if self._config_path else Path.cwd()

    @property
    def log_dir(self) -> Path:
        path = Path(self.logging.dir)
        return path if path.is_absolute() else self.root_dir / path

    @property
    def hermes_home(self) -> Path:
        if self.agent.hermes_home.strip():
            return Path(os.path.expandvars(self.agent.hermes_home.strip()))
        base = os.environ.get("LOCALAPPDATA", "").strip() or str(Path.home() / "AppData" / "Local")
        return Path(base) / "aadi" / "hermes"

    def provider_settings(self) -> OpenAICompatProvider | AnthropicProvider:
        return getattr(self.llm, self.llm.provider)


def find_config(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Locate config.toml: explicit path, then $AADI_CONFIG, then cwd and its
    parents, then the repo root this package was installed from."""
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        return path.resolve()

    env_path = os.environ.get("AADI_CONFIG", "").strip()
    if env_path:
        path = Path(env_path)
        if not path.is_file():
            raise ConfigError(f"AADI_CONFIG points to a missing file: {path}")
        return path.resolve()

    cwd = Path.cwd()
    for folder in (cwd, *cwd.parents):
        candidate = folder / CONFIG_FILENAME
        if candidate.is_file():
            return candidate.resolve()

    # python/src/aadi_brain/config.py -> repo root is three levels above src.
    repo_candidate = Path(__file__).resolve().parents[3] / CONFIG_FILENAME
    if repo_candidate.is_file():
        return repo_candidate

    raise ConfigError(
        f"Could not find {CONFIG_FILENAME}. Run from the project folder, "
        "pass --config, or set AADI_CONFIG."
    )


def load_settings(
    path: str | os.PathLike[str] | None = None,
    *,
    load_env: bool = True,
    override_env: bool = False,
) -> Settings:
    config_path = find_config(path)

    if load_env:
        # override=False at startup so shell env vars win; override=True on live reload
        # so a newly saved API key in .env takes effect immediately.
        load_dotenv(config_path.parent / ENV_FILENAME, override=override_env)

    try:
        with config_path.open("rb") as fh:
            raw = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{config_path} is not valid TOML: {exc}") from exc

    try:
        settings = Settings.model_validate(raw)
    except ValidationError as exc:
        problems = "\n".join(
            f"  - {'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigError(f"Invalid settings in {config_path}:\n{problems}") from exc

    settings._config_path = config_path
    return settings
