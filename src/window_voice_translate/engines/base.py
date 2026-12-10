"""Abstract base interfaces for swappable STT and Translation engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from window_voice_translate.core.types import (
    ComputeMode,
    SttEngineType,
    SttResult,
    SupportedLanguage,
    TranslationEngineType,
    TranslationResult,
)


class SttEngine(ABC):
    engine_type: SttEngineType

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @property
    @abstractmethod
    def runtime_device(self) -> str: ...

    @abstractmethod
    def initialize(
        self,
        language: SupportedLanguage,
        direct_to_english: bool = False,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> None: ...

    @abstractmethod
    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: SupportedLanguage,
        direct_to_english: bool = False,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> SttResult: ...

    @abstractmethod
    def release(self) -> None: ...


class TranslationEngine(ABC):
    engine_type: TranslationEngineType

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @property
    @abstractmethod
    def runtime_device(self) -> str: ...

    @abstractmethod
    def initialize(
        self,
        source: SupportedLanguage,
        target: SupportedLanguage,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> None: ...

    @abstractmethod
    def translate(
        self,
        text: str,
        source: SupportedLanguage,
        target: SupportedLanguage,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> TranslationResult: ...

    @abstractmethod
    def release(self) -> None: ...
