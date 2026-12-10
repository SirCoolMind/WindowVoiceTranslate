"""Atomic JSON persistence for AppSettings."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Callable

from window_voice_translate import CONFIG_PATH
from window_voice_translate.core.types import (
    AppSettings,
    AudioSourceMode,
    ComputeMode,
    LlmBackend,
    SttEngineType,
    SupportedLanguage,
    TranslationEngineType,
)


def _encode_value(val: object) -> object:
    if isinstance(val, Enum):
        return val.value
    return val


def _enum_from_value(enum_cls: type[Enum], raw: object, default: Enum) -> Enum:
    if isinstance(raw, enum_cls):
        return raw
    for member in enum_cls:
        if member.value == raw:
            return member
    return default


class SettingsRepository:
    def __init__(self, path: Path = CONFIG_PATH) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._settings = self._load_from_disk()
        self._listeners: list[Callable[[AppSettings], None]] = []

    def get(self) -> AppSettings:
        with self._lock:
            return AppSettings(**asdict(self._settings))

    def subscribe(self, cb: Callable[[AppSettings], None]) -> None:
        with self._lock:
            if cb not in self._listeners:
                self._listeners.append(cb)

    def update(self, **changes: object) -> AppSettings:
        with self._lock:
            data = asdict(self._settings)
            for k, v in changes.items():
                if k in data:
                    data[k] = v
            self._settings = self._coerce(data)
            self._save_to_disk(self._settings)
            snapshot = AppSettings(**asdict(self._settings))
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(snapshot)
            except Exception:
                pass
        return snapshot

    def _coerce(self, raw: dict) -> AppSettings:
        d = AppSettings()
        if "llm_backend" in raw:
            llm_backend = _enum_from_value(LlmBackend, raw.get("llm_backend"), d.llm_backend)  # type: ignore[arg-type]
        elif bool(raw.get("ollama_enabled", False)):
            llm_backend = LlmBackend.OLLAMA
        else:
            llm_backend = d.llm_backend

        api_url = raw.get("llm_api_base_url")
        if api_url is None:
            if llm_backend == LlmBackend.OLLAMA and raw.get("ollama_base_url"):
                api_url = str(raw.get("ollama_base_url"))
            else:
                api_url = d.llm_api_base_url

        api_model = raw.get("llm_api_model")
        if api_model is None:
            if llm_backend == LlmBackend.OLLAMA and raw.get("ollama_model"):
                api_model = str(raw.get("ollama_model"))
            else:
                api_model = d.llm_api_model

        return AppSettings(
            source_language=_enum_from_value(SupportedLanguage, raw.get("source_language"), d.source_language),  # type: ignore[arg-type]
            target_language=_enum_from_value(SupportedLanguage, raw.get("target_language"), d.target_language),  # type: ignore[arg-type]
            stt_engine=_enum_from_value(SttEngineType, raw.get("stt_engine"), d.stt_engine),  # type: ignore[arg-type]
            translation_engine=_enum_from_value(TranslationEngineType, raw.get("translation_engine"), d.translation_engine),  # type: ignore[arg-type]
            audio_source=_enum_from_value(AudioSourceMode, raw.get("audio_source"), d.audio_source),  # type: ignore[arg-type]
            compute_mode=_enum_from_value(ComputeMode, raw.get("compute_mode"), d.compute_mode),  # type: ignore[arg-type]
            output_device_index=raw.get("output_device_index"),
            input_device_index=raw.get("input_device_index"),
            target_app_pid=raw.get("target_app_pid"),
            target_app_name=str(raw.get("target_app_name") or ""),
            vad_min_silence_sec=max(0.2, min(2.0, float(raw.get("vad_min_silence_sec", d.vad_min_silence_sec)))),
            vad_max_chunk_sec=max(2.0, min(15.0, float(raw.get("vad_max_chunk_sec", d.vad_max_chunk_sec)))),
            overlay_max_utterances=max(1, min(3, int(raw.get("overlay_max_utterances", d.overlay_max_utterances)))),
            overlay_opacity=max(0.25, min(0.98, float(raw.get("overlay_opacity", d.overlay_opacity)))),
            overlay_font_size=max(12, min(36, int(raw.get("overlay_font_size", d.overlay_font_size)))),
            show_original=bool(raw.get("show_original", d.show_original)),
            show_romanization=bool(raw.get("show_romanization", d.show_romanization)),
            show_latency_badge=bool(raw.get("show_latency_badge", d.show_latency_badge)),
            overlay_x=int(raw.get("overlay_x", d.overlay_x)),
            overlay_y=int(raw.get("overlay_y", d.overlay_y)),
            overlay_width=max(420, int(raw.get("overlay_width", d.overlay_width))),
            overlay_height=max(120, int(raw.get("overlay_height", d.overlay_height))),
            llm_backend=llm_backend,  # type: ignore[arg-type]
            llm_model_id=str(raw.get("llm_model_id") or d.llm_model_id),
            llm_custom_gguf_path=str(raw.get("llm_custom_gguf_path") or ""),
            llm_uncensored_slang=bool(raw.get("llm_uncensored_slang", d.llm_uncensored_slang)),
            llm_api_base_url=str(api_url or d.llm_api_base_url),
            llm_api_model=str(api_model or ""),
            llm_api_key=str(raw.get("llm_api_key") or ""),
            ollama_enabled=(llm_backend == LlmBackend.OLLAMA),
            ollama_base_url=str(raw.get("ollama_base_url") or d.ollama_base_url),
            ollama_model=str(raw.get("ollama_model") or d.ollama_model),
        )

    def _load_from_disk(self) -> AppSettings:
        if not self._path.exists():
            return AppSettings()
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return self._coerce(raw)
        except Exception:
            pass
        return AppSettings()

    def _save_to_disk(self, settings: AppSettings) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: _encode_value(v) for k, v in asdict(settings).items()}
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path)
