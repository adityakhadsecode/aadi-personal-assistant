"""Small ctypes wrappers around the Win32 calls Aadi's tools need.

Only the standard library: keys, windows, processes, clipboard, power status
and the speaker volume (Core Audio through raw COM vtables).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from ctypes import wintypes
from dataclasses import dataclass

if os.name != "nt":  # pragma: no cover - Aadi's tools are Windows-only
    raise ImportError("aadi_brain.tools.winapi needs Windows")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")
ole32 = ctypes.OleDLL("ole32")

HWND = wintypes.HWND
LPARAM = wintypes.LPARAM

# --------------------------------------------------------------------------- keys

KEYEVENTF_EXTENDEDKEY = 0x1
KEYEVENTF_KEYUP = 0x2
VK_MENU = 0x12
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3

user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
user32.keybd_event.restype = None


def press_key(vk: int, *, extended: bool = True) -> None:
    flags = KEYEVENTF_EXTENDEDKEY if extended else 0
    user32.keybd_event(vk, 0, flags, 0)
    user32.keybd_event(vk, 0, flags | KEYEVENTF_KEYUP, 0)


# ------------------------------------------------------------------------ windows

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, HWND, LPARAM)
user32.EnumWindows.argtypes = [WNDENUMPROC, LPARAM]
user32.EnumWindows.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsWindow.argtypes = [HWND]
user32.IsWindow.restype = wintypes.BOOL
user32.IsIconic.argtypes = [HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.IsZoomed.argtypes = [HWND]
user32.IsZoomed.restype = wintypes.BOOL
user32.GetWindowTextLengthW.argtypes = [HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindow.argtypes = [HWND, wintypes.UINT]
user32.GetWindow.restype = HWND
user32.GetWindowLongPtrW.argtypes = [HWND, ctypes.c_int]
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.GetWindowThreadProcessId.argtypes = [HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.ShowWindow.argtypes = [HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.SetForegroundWindow.argtypes = [HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.BringWindowToTop.argtypes = [HWND]
user32.BringWindowToTop.restype = wintypes.BOOL
user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = HWND
user32.PostMessageW.argtypes = [HWND, wintypes.UINT, wintypes.WPARAM, LPARAM]
user32.PostMessageW.restype = wintypes.BOOL
dwmapi.DwmGetWindowAttribute.argtypes = [HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long

kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL

GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x80
DWMWA_CLOAKED = 14
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SW_MAXIMIZE = 3
SW_MINIMIZE = 6
SW_RESTORE = 9
WM_CLOSE = 0x0010


@dataclass(frozen=True, slots=True)
class Window:
    hwnd: int
    title: str
    exe: str  # "chrome" for chrome.exe; "" if unknown
    minimized: bool


def _process_exe(hwnd: int) -> str:
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return ""
        return os.path.splitext(os.path.basename(buf.value))[0].lower()
    finally:
        kernel32.CloseHandle(handle)


def _cloaked(hwnd: int) -> bool:
    value = ctypes.c_int(0)
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(value), ctypes.sizeof(value)) != 0:
        return False
    return value.value != 0


def list_windows() -> list[Window]:
    """Top-level app windows the user can see in the taskbar, front to back."""
    found: list[Window] = []

    @WNDENUMPROC
    def visit(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.GetWindow(hwnd, GW_OWNER):
            return True
        if user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW or _cloaked(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title and title not in ("Program Manager", "Windows Input Experience"):
            found.append(Window(int(hwnd), title, _process_exe(hwnd), bool(user32.IsIconic(hwnd))))
        return True

    user32.EnumWindows(visit, 0)
    return found


def focus_window(hwnd: int) -> bool:
    """Bring a window to the front. Windows only lets the foreground app do
    that; a tapped Alt key lifts the lock for the next call."""
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    user32.keybd_event(VK_MENU, 0, 0, 0)
    try:
        ok = user32.SetForegroundWindow(hwnd)
    finally:
        user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
    user32.BringWindowToTop(hwnd)
    return bool(ok)


def show_window(hwnd: int, how: int) -> None:
    user32.ShowWindow(hwnd, how)


def close_window(hwnd: int) -> None:
    """Ask the window to close, as its X button would (the app may ask to save)."""
    user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)


def window_exists(hwnd: int) -> bool:
    return bool(user32.IsWindow(hwnd))


# ---------------------------------------------------------------------- clipboard

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

user32.OpenClipboard.argtypes = [HWND]
user32.OpenClipboard.restype = wintypes.BOOL
user32.CloseClipboard.argtypes = []
user32.CloseClipboard.restype = wintypes.BOOL
user32.EmptyClipboard.argtypes = []
user32.EmptyClipboard.restype = wintypes.BOOL
user32.GetClipboardData.argtypes = [wintypes.UINT]
user32.GetClipboardData.restype = wintypes.HANDLE
user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
user32.SetClipboardData.restype = wintypes.HANDLE
user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalLock.restype = ctypes.c_void_p
kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalUnlock.restype = wintypes.BOOL
kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalFree.restype = wintypes.HGLOBAL


class _Clipboard:
    def __enter__(self):
        # Another app may hold it for a moment.
        for _ in range(20):
            if user32.OpenClipboard(None):
                return self
            time.sleep(0.025)
        raise OSError("the clipboard is busy")

    def __exit__(self, *exc):
        user32.CloseClipboard()


def get_clipboard_text() -> str | None:
    """The clipboard's text, or None if it holds no text (an image, files)."""
    with _Clipboard():
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)


def set_clipboard_text(text: str) -> None:
    data = ctypes.create_unicode_buffer(text)
    size = ctypes.sizeof(data)
    with _Clipboard():
        user32.EmptyClipboard()
        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, size)
        if not handle:
            raise OSError("out of memory for the clipboard")
        ptr = kernel32.GlobalLock(handle)
        ctypes.memmove(ptr, data, size)
        kernel32.GlobalUnlock(handle)
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            kernel32.GlobalFree(handle)
            raise OSError("could not set the clipboard")


# -------------------------------------------------------------------------- power


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", wintypes.BYTE),
        ("BatteryFlag", wintypes.BYTE),
        ("BatteryLifePercent", wintypes.BYTE),
        ("SystemStatusFlag", wintypes.BYTE),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


kernel32.GetSystemPowerStatus.argtypes = [ctypes.POINTER(SYSTEM_POWER_STATUS)]
kernel32.GetSystemPowerStatus.restype = wintypes.BOOL
user32.LockWorkStation.argtypes = []
user32.LockWorkStation.restype = wintypes.BOOL


@dataclass(frozen=True, slots=True)
class Power:
    plugged_in: bool | None
    percent: int | None
    seconds_left: int | None
    has_battery: bool


def power_status() -> Power:
    st = SYSTEM_POWER_STATUS()
    if not kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        raise ctypes.WinError(ctypes.get_last_error())
    flag = st.BatteryFlag & 0xFF
    return Power(
        plugged_in={0: False, 1: True}.get(st.ACLineStatus & 0xFF),
        percent=None if (st.BatteryLifePercent & 0xFF) == 255 else st.BatteryLifePercent & 0xFF,
        seconds_left=None if st.BatteryLifeTime == 0xFFFFFFFF else int(st.BatteryLifeTime),
        has_battery=not (flag & 128) and flag != 255,
    )


def lock_workstation() -> None:
    if not user32.LockWorkStation():
        raise ctypes.WinError(ctypes.get_last_error())


# ---------------------------------------------------------------- speaker volume
# Core Audio: IMMDeviceEnumerator -> default render IMMDevice -> IAudioEndpointVolume.


class GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD), ("Data4", wintypes.BYTE * 8)]

    @classmethod
    def parse(cls, text: str) -> GUID:
        h = text.strip("{}").replace("-", "")
        g = cls(int(h[0:8], 16), int(h[8:12], 16), int(h[12:16], 16))
        for i in range(8):
            g.Data4[i] = int(h[16 + 2 * i : 18 + 2 * i], 16)
        return g


CLSID_MMDeviceEnumerator = GUID.parse("BCDE0395-E52F-467C-8E3D-C4579291692E")
IID_IMMDeviceEnumerator = GUID.parse("A95664D2-9614-4F35-A746-DE8DB63617E6")
IID_IAudioEndpointVolume = GUID.parse("5CDF2C82-841E-4546-9722-0CF74078229A")
CLSCTX_ALL = 0x17
E_RENDER, E_MULTIMEDIA = 0, 1
RPC_E_CHANGED_MODE = -2147417850


def _com_call(obj: ctypes.c_void_p, index: int, *argtypes):
    """Method `index` of a COM object's vtable, bound to the object."""
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p, *argtypes)
    fn = proto(vtable[index])
    return lambda *args: fn(obj, *args)


def _release(obj: ctypes.c_void_p) -> None:
    if obj:
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])(obj)


class EndpointVolume:
    """The default speaker's master volume. Use as a context manager."""

    def __enter__(self) -> EndpointVolume:
        try:
            ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
            self._uninit = True
        except OSError as exc:
            if exc.winerror != RPC_E_CHANGED_MODE:
                raise
            self._uninit = False  # this thread already has COM in another mode: fine
        self._enum = ctypes.c_void_p()
        self._device = ctypes.c_void_p()
        self._volume = ctypes.c_void_p()
        try:
            ole32.CoCreateInstance(
                ctypes.byref(CLSID_MMDeviceEnumerator), None, CLSCTX_ALL,
                ctypes.byref(IID_IMMDeviceEnumerator), ctypes.byref(self._enum),
            )
            # IMMDeviceEnumerator::GetDefaultAudioEndpoint
            _com_call(self._enum, 4, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))(
                E_RENDER, E_MULTIMEDIA, ctypes.byref(self._device)
            )
            # IMMDevice::Activate
            _com_call(self._device, 3, ctypes.POINTER(GUID), wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.byref(IID_IAudioEndpointVolume), CLSCTX_ALL, None, ctypes.byref(self._volume)
            )
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        for obj in (self._volume, self._device, self._enum):
            _release(obj)
        self._volume = self._device = self._enum = ctypes.c_void_p()
        if self._uninit:
            ole32.CoUninitialize()
            self._uninit = False

    @property
    def level(self) -> float:
        value = ctypes.c_float()
        _com_call(self._volume, 9, ctypes.POINTER(ctypes.c_float))(ctypes.byref(value))  # GetMasterVolumeLevelScalar
        return value.value

    @level.setter
    def level(self, value: float) -> None:
        _com_call(self._volume, 7, ctypes.c_float, ctypes.c_void_p)(max(0.0, min(1.0, value)), None)

    @property
    def muted(self) -> bool:
        value = wintypes.BOOL()
        _com_call(self._volume, 15, ctypes.POINTER(wintypes.BOOL))(ctypes.byref(value))  # GetMute
        return bool(value.value)

    @muted.setter
    def muted(self, value: bool) -> None:
        _com_call(self._volume, 14, wintypes.BOOL, ctypes.c_void_p)(bool(value), None)  # SetMute


# ------------------------------------------------------------------- PowerShell

CREATE_NO_WINDOW = 0x08000000


def powershell(script: str, *, timeout: float = 15.0) -> str:
    """Run a short PowerShell script without a console window; return stdout."""
    done = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=CREATE_NO_WINDOW,
        stdin=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        raise OSError((done.stderr or done.stdout or f"exit code {done.returncode}").strip()[:300])
    return done.stdout
