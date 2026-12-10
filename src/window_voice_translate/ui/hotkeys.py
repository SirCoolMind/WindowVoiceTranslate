"""Global Windows hotkeys via RegisterHotKey + QAbstractNativeEventFilter."""

from __future__ import annotations

import ctypes
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Signal

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000

HOTKEY_PAUSE_ID = 101      # Ctrl+Alt+P
HOTKEY_TOGGLE_ID = 102     # Ctrl+Alt+H
HOTKEY_LOCK_ID = 103       # Ctrl+Alt+L


class GlobalHotkeyManager(QObject, QAbstractNativeEventFilter):
    pause_triggered = Signal()
    toggle_overlay_triggered = Signal()
    toggle_lock_triggered = Signal()

    def __init__(self) -> None:
        QObject.__init__(self)
        QAbstractNativeEventFilter.__init__(self)
        self._registered_ids: list[int] = []

    def register_all(self) -> dict[str, bool]:
        user32 = ctypes.windll.user32
        specs = [
            (HOTKEY_PAUSE_ID, ord("P"), "Ctrl+Alt+P"),
            (HOTKEY_TOGGLE_ID, ord("H"), "Ctrl+Alt+H"),
            (HOTKEY_LOCK_ID, ord("L"), "Ctrl+Alt+L"),
        ]
        results: dict[str, bool] = {}
        mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
        for hk_id, vk, label in specs:
            ok = bool(user32.RegisterHotKey(None, hk_id, mods, vk))
            if ok:
                self._registered_ids.append(hk_id)
            results[label] = ok
        return results

    def unregister_all(self) -> None:
        user32 = ctypes.windll.user32
        for hk_id in self._registered_ids:
            try:
                user32.UnregisterHotKey(None, hk_id)
            except Exception:
                pass
        self._registered_ids.clear()

    def nativeEventFilter(self, event_type, message):  # type: ignore[override]
        if event_type == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                hk_id = int(msg.wParam)
                if hk_id == HOTKEY_PAUSE_ID:
                    self.pause_triggered.emit()
                elif hk_id == HOTKEY_TOGGLE_ID:
                    self.toggle_overlay_triggered.emit()
                elif hk_id == HOTKEY_LOCK_ID:
                    self.toggle_lock_triggered.emit()
        return False, 0
