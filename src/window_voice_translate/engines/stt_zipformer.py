"""Zipformer Korean (KsponSpeech) STT engine via sherpa-onnx."""

from __future__ import annotations

import threading
import time

import numpy as np
import sherpa_onnx

from window_voice_translate.core.types import ComputeMode, SttEngineType, SttResult, SupportedLanguage
from window_voice_translate.engines.base import SttEngine
from window_voice_translate.models.manager import ModelManager


class ZipformerKoreanSttEngine(SttEngine):
    engine_type = SttEngineType.ZIPFORMER_KO

    def __init__(self, model_manager: ModelManager) -> None:
        self._model_manager = model_manager
        self._lock = threading.Lock()
        self._recognizer: sherpa_onnx.OfflineRecognizer | None = None

    def initialize(
        self,
        language: SupportedLanguage,
        direct_to_english: bool = False,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> None:
        with self._lock:
            if self._recognizer is not None:
                return
            files = self._model_manager.resolve_zipformer_files()
            if not files:
                raise RuntimeError(
                    "Zipformer Korean model not downloaded. Open Models tab to download it."
                )

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(files["encoder"]),
                decoder=str(files["decoder"]),
                joiner=str(files["joiner"]),
                tokens=str(files["tokens"]),
                num_threads=4,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                model_type="transducer",
                provider="cpu",
                debug=False,
            )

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
            text = stream.result.text.strip()
            latency_ms = int((time.perf_counter_ns() - t0) // 1_000_000)
            return SttResult(
                text=text,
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
