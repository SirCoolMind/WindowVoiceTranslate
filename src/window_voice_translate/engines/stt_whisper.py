"""Whisper Small & Large-v3-Turbo STT engines via faster-whisper (CUDA/CPU)."""

from __future__ import annotations

import threading
import time

import numpy as np

from window_voice_translate.core.cuda_env import configure_environment, is_cuda_available
from window_voice_translate.core.romanizer import contains_hangul
from window_voice_translate.core.types import ComputeMode, SttEngineType, SttResult, SupportedLanguage
from window_voice_translate.engines.base import SttEngine
from window_voice_translate.models.manager import ModelManager


def _map_whisper_lang(language: SupportedLanguage) -> str | None:
    if language == SupportedLanguage.AUTO:
        return None
    return language.value


class WhisperSttEngine(SttEngine):
    def __init__(self, engine_type: SttEngineType, model_manager: ModelManager) -> None:
        if not engine_type.is_whisper:
            raise ValueError(f"Unsupported Whisper engine type: {engine_type}")
        self.engine_type = engine_type
        self._model_manager = model_manager
        self._lock = threading.Lock()
        self._model = None
        self._loaded_key: tuple[str, str, str] | None = None

    def _resolve_device(self, compute_mode: ComputeMode) -> tuple[str, str]:
        if compute_mode == ComputeMode.CPU_ONLY:
            return "cpu", "int8"
        cuda_ok, _ = is_cuda_available()
        if cuda_ok:
            return "cuda", "int8_float16"
        return "cpu", "int8"

    def initialize(
        self,
        language: SupportedLanguage,
        direct_to_english: bool = False,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> None:
        configure_environment()
        with self._lock:
            model_dir = self._model_manager.resolve_model_path(self.engine_type.model_id)
            if not model_dir:
                raise RuntimeError(
                    f"{self.engine_type.display_name} not downloaded. Open Models tab to download it."
                )

            device, compute_type = self._resolve_device(compute_mode)
            key = (str(model_dir), device, compute_type)
            if self._model is not None and self._loaded_key == key:
                return

            from faster_whisper import WhisperModel

            self._model = None
            self._model = WhisperModel(
                str(model_dir),
                device=device,
                compute_type=compute_type,
                cpu_threads=6,
                local_files_only=True,
            )
            self._loaded_key = key

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: SupportedLanguage,
        direct_to_english: bool = False,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> SttResult:
        self.initialize(language, direct_to_english, compute_mode)
        with self._lock:
            assert self._model is not None
            audio = samples.astype(np.float32, copy=False)
            lang_code = _map_whisper_lang(language)
            task = "translate" if direct_to_english else "transcribe"

            t0 = time.perf_counter_ns()
            segments, _info = self._model.transcribe(
                audio,
                language=lang_code,
                task=task,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            latency_ms = int((time.perf_counter_ns() - t0) // 1_000_000)

            warning: str | None = None
            already_en = direct_to_english
            if (
                direct_to_english
                and self.engine_type == SttEngineType.WHISPER_TURBO
                and text
                and contains_hangul(text)
            ):
                warning = (
                    "Whisper Large-v3-Turbo may keep Hangul in Direct-to-EN mode; "
                    "use Whisper Small for Direct-to-EN or NLLB/Local LLM with Turbo."
                )
                already_en = False

            return SttResult(
                text=text,
                latency_ms=latency_ms,
                already_translated_to_english=already_en,
                warning=warning,
            )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def runtime_device(self) -> str:
        if self._model is None or not self._loaded_key:
            return "OFF"
        return "GPU" if self._loaded_key[1] == "cuda" else "CPU"

    def release(self) -> None:
        with self._lock:
            self._model = None
            self._loaded_key = None
