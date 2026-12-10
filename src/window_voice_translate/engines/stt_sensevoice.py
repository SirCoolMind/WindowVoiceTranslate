"""SenseVoice Small (int8, 2024-07-17) STT engine via sherpa-onnx."""

from __future__ import annotations

import re
import threading
import time

import numpy as np
import sherpa_onnx

from window_voice_translate.core.types import ComputeMode, SttEngineType, SttResult, SupportedLanguage
from window_voice_translate.engines.base import SttEngine
from window_voice_translate.models.manager import ModelManager

_TAG_RE = re.compile(r"<\|[^|]+\|>")


def _map_sensevoice_lang(language: SupportedLanguage) -> str:
    return {
        SupportedLanguage.KOREAN: "ko",
        SupportedLanguage.ENGLISH: "en",
        SupportedLanguage.JAPANESE: "ja",
        SupportedLanguage.CHINESE: "zh",
    }.get(language, "auto")


class SenseVoiceSttEngine(SttEngine):
    engine_type = SttEngineType.SENSE_VOICE

    def __init__(self, model_manager: ModelManager) -> None:
        self._model_manager = model_manager
        self._lock = threading.Lock()
        self._recognizer: sherpa_onnx.OfflineRecognizer | None = None
        self._configured_lang: str | None = None

    def initialize(
        self,
        language: SupportedLanguage,
        direct_to_english: bool = False,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> None:
        with self._lock:
            files = self._model_manager.resolve_sensevoice_files()
            if not files:
                raise RuntimeError(
                    "SenseVoice Small (2024-07-17) not downloaded. Open Models tab to download it."
                )

            target_lang = _map_sensevoice_lang(language)
            if self._recognizer is not None and self._configured_lang == target_lang:
                return

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(files["model"]),
                tokens=str(files["tokens"]),
                num_threads=4,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                debug=False,
                provider="cpu",
                language=target_lang,
                use_itn=True,
            )
            self._configured_lang = target_lang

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
            assert self._recognizer is not None
            t0 = time.perf_counter_ns()
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples.astype(np.float32, copy=False))
            self._recognizer.decode_stream(stream)
            raw_text = stream.result.text
            latency_ms = int((time.perf_counter_ns() - t0) // 1_000_000)
            cleaned = _TAG_RE.sub("", raw_text).strip()
            return SttResult(
                text=cleaned,
                latency_ms=latency_ms,
                already_translated_to_english=False,
            )

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    @property
    def runtime_device(self) -> str:
        return "CPU" if self.is_loaded else "OFF"

    def release(self) -> None:
        with self._lock:
            self._recognizer = None
            self._configured_lang = None
