"""Ask Windows not to go to sleep while this program runs (owner, 2026-11-30). Nothing is changed in the
Windows settings: the request belongs to this process and ends with it, even if it is killed. The screen
may still turn off. It cannot stop a closed lid, an empty battery, a restart or a manual sleep."""

from __future__ import annotations

import ctypes
import os

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def _set(flags: int) -> bool:
    if os.name != "nt":
        return False
    f = ctypes.windll.kernel32.SetThreadExecutionState
    f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_uint
    return f(flags) != 0                  # 0 = Windows refused


def keep_awake() -> bool:
    return _set(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def allow_sleep() -> bool:
    return _set(ES_CONTINUOUS)


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
                ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", ctypes.c_uint32), ("BatteryFullLifeTime", ctypes.c_uint32)]


def on_battery() -> bool | None:
    """True: running on battery; False: plugged in; None: unknown."""
    if os.name != "nt":
        return None
    s = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return None
    return {0: True, 1: False}.get(s.ACLineStatus)
