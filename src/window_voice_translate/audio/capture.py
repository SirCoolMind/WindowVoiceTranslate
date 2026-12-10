"""Windows WASAPI loopback (system & per-app), microphone capture, and device/app listing."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import psutil
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly

from window_voice_translate import BIN_DIR
from window_voice_translate.core.types import AudioSourceMode

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
CHUNK_FRAMES_16K = 512  # 32 ms at 16kHz (matches Silero VAD window)

_IGNORED_PROCESS_NAMES = {
    "system",
    "system idle process",
    "registry",
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "svchost.exe",
    "fontdrvhost.exe",
    "dwm.exe",
    "memory compression",
    "audiodg.exe",
    "conhost.exe",
    "wasapi-proc-loopback.exe",
}


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    index: int
    name: str
    sample_rate: int
    channels: int
    is_loopback: bool
    is_default: bool = False


@dataclass(frozen=True, slots=True)
class RunningAppInfo:
    pid: int
    name: str
    display_label: str
    has_active_audio: bool = False


def list_output_devices() -> list[AudioDeviceInfo]:
    """List WASAPI loopback devices (corresponding to output speakers/headphones)."""
    devices: list[AudioDeviceInfo] = []
    pa = pyaudio.PyAudio()
    try:
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_out_idx = int(wasapi_info.get("defaultOutputDevice", -1))
            default_out_name = (
                pa.get_device_info_by_index(default_out_idx).get("name", "")
                if default_out_idx >= 0
                else ""
            )
        except Exception:
            default_out_name = ""

        for dev in pa.get_loopback_device_info_generator():
            name = str(dev.get("name", "Unknown Loopback"))
            is_default = bool(default_out_name and default_out_name in name)
            devices.append(
                AudioDeviceInfo(
                    index=int(dev["index"]),
                    name=name,
                    sample_rate=int(dev.get("defaultSampleRate", 48000)),
                    channels=int(dev.get("maxInputChannels", 2)) or 2,
                    is_loopback=True,
                    is_default=is_default,
                )
            )
    except Exception as exc:
        logger.warning("Failed to list WASAPI loopback devices: %s", exc)
    finally:
        pa.terminate()
    return devices


def list_input_devices() -> list[AudioDeviceInfo]:
    """List microphone / input capture devices."""
    devices: list[AudioDeviceInfo] = []
    pa = pyaudio.PyAudio()
    try:
        try:
            default_in_idx = int(pa.get_default_input_device_info().get("index", -1))
        except Exception:
            default_in_idx = -1

        for idx in range(pa.get_device_count()):
            dev = pa.get_device_info_by_index(idx)
            if dev.get("isLoopbackDevice", False):
                continue
            max_in = int(dev.get("maxInputChannels", 0))
            if max_in <= 0:
                continue
            devices.append(
                AudioDeviceInfo(
                    index=idx,
                    name=str(dev.get("name", f"Mic {idx}")),
                    sample_rate=int(dev.get("defaultSampleRate", 16000)),
                    channels=min(max_in, 2),
                    is_loopback=False,
                    is_default=(idx == default_in_idx),
                )
            )
    except Exception as exc:
        logger.warning("Failed to list input devices: %s", exc)
    finally:
        pa.terminate()
    return devices


def _get_active_audio_pids() -> set[int]:
    active: set[int] = set()
    try:
        from pycaw.pycaw import AudioUtilities

        for session in AudioUtilities.GetAllSessions():
            if session.Process is not None:
                active.add(int(session.Process.pid))
    except Exception:
        pass
    return active


def list_running_apps() -> list[RunningAppInfo]:
    """Return deduplicated running user apps sorted with active audio sessions first.

    For multi-process apps (Chrome/Edge/Discord), picks the lowest-PID root process
    because `wasapi-proc-loopback.exe` captures the entire process tree.
    """
    active_pids = _get_active_audio_pids()
    grouped: dict[str, list[tuple[int, float, bool]]] = {}

    for proc in psutil.process_iter(["pid", "name", "create_time", "username"]):
        try:
            name = proc.info.get("name") or ""
            pid = int(proc.info["pid"])
            if not name or name.lower() in _IGNORED_PROCESS_NAMES:
                continue
            if not proc.info.get("username"):
                continue
            ctime = float(proc.info.get("create_time") or 0.0)
            is_audio = pid in active_pids
            grouped.setdefault(name, []).append((pid, ctime, is_audio))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    apps: list[RunningAppInfo] = []
    for name, entries in grouped.items():
        has_audio = any(e[2] for e in entries)
        # Prefer earliest created process (browser root) so PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE covers all tabs/audio subprocesses
        entries.sort(key=lambda e: e[1])
        root_pid = entries[0][0]
        base = name[:-4] if name.lower().endswith(".exe") else name
        tag = " [Audio]" if has_audio else ""
        apps.append(
            RunningAppInfo(
                pid=root_pid,
                name=name,
                display_label=f"{base} (PID {root_pid}){tag}",
                has_active_audio=has_audio,
            )
        )

    apps.sort(key=lambda a: (not a.has_active_audio, a.name.lower()))
    return apps


def resample_to_16k_mono(pcm: np.ndarray, src_rate: int, src_channels: int) -> np.ndarray:
    if pcm.size == 0:
        return np.empty(0, dtype=np.float32)
    if src_channels > 1:
        usable = (pcm.size // src_channels) * src_channels
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        mono = pcm[:usable].reshape(-1, src_channels).mean(axis=1, dtype=np.float32)
    else:
        mono = pcm.astype(np.float32, copy=False)

    if src_rate == TARGET_SAMPLE_RATE:
        return np.ascontiguousarray(mono, dtype=np.float32)

    from math import gcd

    g = gcd(TARGET_SAMPLE_RATE, src_rate)
    up = TARGET_SAMPLE_RATE // g
    down = src_rate // g
    resampled = resample_poly(mono, up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


class AudioCaptureWorker(threading.Thread):
    """Captures audio into 16kHz mono float32 chunks and emits via callback."""

    def __init__(
        self,
        mode: AudioSourceMode,
        on_chunk: Callable[[np.ndarray], None],
        on_silence_warning: Callable[[bool], None],
        on_error: Callable[[str], None],
        output_device_index: int | None = None,
        input_device_index: int | None = None,
        target_app_pid: int | None = None,
    ) -> None:
        super().__init__(daemon=True, name="AudioCaptureWorker")
        self.mode = mode
        self._on_chunk = on_chunk
        self._on_silence_warning = on_silence_warning
        self._on_error = on_error
        self._output_device_index = output_device_index
        self._input_device_index = input_device_index
        self._target_app_pid = target_app_pid
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def run(self) -> None:
        try:
            if self.mode == AudioSourceMode.APP_LOOPBACK:
                self._run_app_loopback()
            elif self.mode == AudioSourceMode.SYSTEM_LOOPBACK:
                self._run_pyaudio(is_loopback=True)
            else:
                self._run_pyaudio(is_loopback=False)
        except Exception as exc:
            if not self._stop_event.is_set():
                logger.exception("AudioCaptureWorker error")
                self._on_error(str(exc))

    def _emit_with_silence_watch(
        self,
        chunk_16k: np.ndarray,
        silence_state: list[float],
    ) -> None:
        if chunk_16k.size == 0:
            return
        peak = float(np.max(np.abs(chunk_16k)))
        dt = chunk_16k.size / float(TARGET_SAMPLE_RATE)
        if peak < 0.001:
            silence_state[0] += dt
            if silence_state[0] >= 5.0 and not silence_state[1]:
                silence_state[1] = 1.0
                self._on_silence_warning(True)
        else:
            silence_state[0] = 0.0
            if silence_state[1]:
                silence_state[1] = 0.0
                self._on_silence_warning(False)

        self._on_chunk(chunk_16k)

    def _run_app_loopback(self) -> None:
        exe = BIN_DIR / "wasapi-proc-loopback.exe"
        if not exe.is_file():
            raise FileNotFoundError(
                f"Per-app loopback helper missing: {exe}"
            )
        if not self._target_app_pid:
            raise ValueError("Select a running app to capture in Per-App mode.")
        if not psutil.pid_exists(self._target_app_pid):
            raise RuntimeError(f"Target PID {self._target_app_pid} is no longer running.")

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [str(exe), "--pid", str(self._target_app_pid)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creation_flags,
        )
        assert self._proc.stdout is not None
        bytes_per_chunk = CHUNK_FRAMES_16K * 4
        silence_state = [0.0, 0.0]

        try:
            while not self._stop_event.is_set():
                raw = self._proc.stdout.read(bytes_per_chunk)
                if not raw:
                    rc = self._proc.poll()
                    if rc is not None and not self._stop_event.is_set():
                        err = ""
                        if self._proc.stderr is not None:
                            err = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
                        raise RuntimeError(err or f"App audio capture exited (code {rc})")
                    break
                usable = (len(raw) // 4) * 4
                if usable == 0:
                    continue
                samples = np.frombuffer(raw[:usable], dtype=np.float32).copy()
                self._emit_with_silence_watch(samples, silence_state)
        finally:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None

    def _run_pyaudio(self, is_loopback: bool) -> None:
        pa = pyaudio.PyAudio()
        stream = None
        try:
            if is_loopback:
                dev = self._pick_loopback_device(pa)
            else:
                dev = self._pick_input_device(pa)

            dev_index = int(dev["index"])
            src_rate = int(dev.get("defaultSampleRate", 48000))
            src_channels = max(1, min(int(dev.get("maxInputChannels", 2)), 2))
            frames_per_buffer = max(256, int(src_rate * 0.032))

            stream = pa.open(
                format=pyaudio.paFloat32,
                channels=src_channels,
                rate=src_rate,
                input=True,
                input_device_index=dev_index,
                frames_per_buffer=frames_per_buffer,
            )

            silence_state = [0.0, 0.0]
            while not self._stop_event.is_set():
                available = stream.get_read_available()
                if available <= 0:
                    time.sleep(0.01)
                    continue
                to_read = min(available, frames_per_buffer * 4)
                raw = stream.read(to_read, exception_on_overflow=False)
                pcm = np.frombuffer(raw, dtype=np.float32)
                chunk_16k = resample_to_16k_mono(pcm, src_rate, src_channels)
                self._emit_with_silence_watch(chunk_16k, silence_state)
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()

    def _pick_loopback_device(self, pa: pyaudio.PyAudio) -> dict:
        if self._output_device_index is not None:
            try:
                dev = pa.get_device_info_by_index(self._output_device_index)
                if dev.get("isLoopbackDevice", False):
                    return dev
            except Exception:
                pass
        return pa.get_default_wasapi_loopback()

    def _pick_input_device(self, pa: pyaudio.PyAudio) -> dict:
        if self._input_device_index is not None:
            try:
                dev = pa.get_device_info_by_index(self._input_device_index)
                if int(dev.get("maxInputChannels", 0)) > 0:
                    return dev
            except Exception:
                pass
        return pa.get_default_input_device_info()
