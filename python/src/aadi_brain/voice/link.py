"""The WebSocket link to aadi-core, and starting aadi-core when it isn't running.

Wire format (see rust/src/server.rs): JSON text frames for control, binary
frames of little-endian float32 mono PCM for audio (mic audio from the core,
TTS audio to the core).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from ..config import Settings
from ..log import get_logger

log = get_logger("core-link")

PROTOCOL = 3


class CoreError(Exception):
    """aadi-core could not be reached or misbehaved."""


@dataclass(frozen=True, slots=True)
class CoreHello:
    protocol: int
    input: str
    input_rate: int
    output: str
    output_rate: int
    mic_rate: int
    tts_rate: int
    barge_in: bool
    mode: str
    hotkey: str
    mute_hotkey: str
    tray: bool
    aec: bool = False

    @classmethod
    def parse(cls, msg: dict[str, Any]) -> CoreHello:
        try:
            fields = {name: msg[name] for name in cls.__dataclass_fields__ if name != "aec"}
            fields["aec"] = bool(msg.get("aec", False))
            return cls(**fields)
        except KeyError as exc:
            raise CoreError(f"aadi-core sent an incomplete hello (missing {exc})") from exc


class CoreLink:
    def __init__(self, ws: ClientConnection, hello: CoreHello) -> None:
        self._ws = ws
        self.hello = hello

    @classmethod
    async def connect(cls, host: str, port: int, *, timeout: float = 5.0) -> CoreLink:
        ws = await connect(
            f"ws://{host}:{port}",
            compression=None,
            proxy=None,  # never route the mic stream through a system proxy
            open_timeout=timeout,
            max_size=16 * 1024 * 1024,
            ping_interval=None,
        )
        try:
            first = await asyncio.wait_for(ws.recv(), timeout)
            msg = json.loads(first)
            if msg.get("type") != "hello":
                raise CoreError(f"aadi-core greeted with {msg.get('type')!r} instead of hello")
            hello = CoreHello.parse(msg)
        except BaseException:
            await ws.close()
            raise
        if hello.protocol != PROTOCOL:
            await ws.close()
            raise CoreError(f"aadi-core speaks protocol {hello.protocol}, this brain speaks {PROTOCOL}: rebuild one of them")
        return cls(ws, hello)

    async def events(self) -> AsyncIterator[dict[str, Any] | np.ndarray]:
        """Control messages as dicts, mic audio as float32 arrays. Ends when the core goes away."""
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    yield np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
                else:
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError:
                        log.warning("aadi-core sent bad JSON: %r", raw[:200])
        except ConnectionClosed:
            return

    async def _send_json(self, msg: dict[str, Any]) -> None:
        try:
            await self._ws.send(json.dumps(msg))
        except ConnectionClosed as exc:
            raise CoreError("the connection to aadi-core closed") from exc

    async def play_start(self, reply_id: int) -> None:
        await self._send_json({"type": "play_start", "id": reply_id})

    async def send_audio(self, pcm: np.ndarray) -> None:
        try:
            await self._ws.send(np.ascontiguousarray(pcm, dtype="<f4").tobytes())
        except ConnectionClosed as exc:
            raise CoreError("the connection to aadi-core closed") from exc

    async def play_end(self, reply_id: int) -> None:
        await self._send_json({"type": "play_end", "id": reply_id})

    async def stop(self) -> None:
        await self._send_json({"type": "stop"})

    async def listen(self, timeout_s: float | None = None) -> None:
        """Open the mic for one answer (push to talk has it closed otherwise)."""
        msg: dict[str, Any] = {"type": "listen"}
        if timeout_s is not None:
            msg["timeout_ms"] = round(timeout_s * 1000)
        await self._send_json(msg)

    async def status(self, state: str) -> None:
        """Tell the core what Aadi is doing, for the tray icon."""
        await self._send_json({"type": "status", "state": state})

    async def ui_event(self, event: str, **fields: Any) -> None:
        """Send a display update to the notch or settings window."""
        await self._send_json({"type": "ui", "event": event, **fields})

    async def test_say(self, wav: Path | str) -> None:
        """Tests: play a WAV into aadi-core's fake mic now (core started with --mic-feed)."""
        await self._send_json({"type": "test_say", "wav": str(Path(wav).resolve())})

    async def test_key(self, action: str) -> None:
        """Tests: press the talk key ("down", "up", "tap") or the mute key ("mute")."""
        await self._send_json({"type": "test_key", "action": action})

    async def shutdown(self) -> None:
        """Ask aadi-core to exit (it removes its tray icon on the way out)."""
        with contextlib.suppress(CoreError):
            await self._send_json({"type": "shutdown"})

    async def aclose(self) -> None:
        await self._ws.close()


# --------------------------------------------------------------------- launcher


def find_core_binary(settings: Settings) -> Path | None:
    override = os.environ.get("AADI_CORE", "").strip()
    if override:
        return Path(override)
    exe = "aadi-core.exe" if os.name == "nt" else "aadi-core"
    for profile in ("release", "debug"):
        candidate = settings.root_dir / "rust" / "target" / profile / exe
        if candidate.is_file():
            return candidate
    return None


class CoreProcess:
    """An aadi-core this brain started (and stops again on exit)."""

    def __init__(self, proc: asyncio.subprocess.Process, log_path: Path, log_file: Any) -> None:
        self.proc = proc
        self.log_path = log_path
        self._log_file = log_file

    @classmethod
    async def start(cls, settings: Settings, extra_args: list[str]) -> CoreProcess:
        binary = find_core_binary(settings)
        if binary is None:
            raise CoreError("aadi-core is not built: run `cargo build --release` in rust/")
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = settings.log_dir / "aadi-core.log"
        log_file = open(log_path, "ab")  # noqa: SIM115 (lives as long as the process)
        log_file.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} start ---\n".encode())
        log_file.flush()
        args = [str(binary), "--config", str(settings.config_path), "serve", *extra_args]
        log.info("starting %s", args)
        proc = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.DEVNULL, stdout=log_file, stderr=log_file
        )
        return cls(proc, log_path, log_file)

    def log_tail(self, lines: int = 8) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.strip().splitlines()[-lines:])

    async def stop(self, *, grace_s: float = 0.0) -> None:
        """Wait up to ``grace_s`` for a clean exit (after a shutdown message), then terminate."""
        if self.proc.returncode is None and grace_s > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.proc.wait(), grace_s)
        if self.proc.returncode is None:
            self.proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.proc.wait(), 5)
            if self.proc.returncode is None:
                self.proc.kill()
                await self.proc.wait()
        self._log_file.close()


async def start_core(settings: Settings, extra_args: list[str]) -> CoreProcess | None:
    """Start aadi-core unless one is already listening. Test flags always get a
    fresh core (an already running one would not have them)."""
    if not extra_args and await _port_open(settings.ipc.host, settings.ipc.port):
        log.info("using the aadi-core already running on %s:%s", settings.ipc.host, settings.ipc.port)
        return None
    return await CoreProcess.start(settings, extra_args)


async def connect_core(
    settings: Settings, process: CoreProcess | None, *, timeout: float = 30.0, link_cls: type[CoreLink] = CoreLink
) -> CoreLink:
    deadline = time.monotonic() + timeout
    while True:
        try:
            return await link_cls.connect(settings.ipc.host, settings.ipc.port)
        except OSError as exc:
            if process and process.proc.returncode is not None:
                raise CoreError(f"aadi-core exited (code {process.proc.returncode}):\n{process.log_tail()}") from exc
            if time.monotonic() > deadline:
                raise CoreError(f"could not reach aadi-core on {settings.ipc.host}:{settings.ipc.port}: {exc}") from exc
            await asyncio.sleep(0.2)


async def _port_open(host: str, port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), 1.0)
    except (OSError, TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()
    return True
