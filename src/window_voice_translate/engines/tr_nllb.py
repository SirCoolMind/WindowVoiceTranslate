"""NLLB-200-distilled-600M (CTranslate2 int8) fast offline translation engine."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path

import sentencepiece as spm

from window_voice_translate.core.cuda_env import configure_environment, is_cuda_available
from window_voice_translate.core.romanizer import contains_hangul
from window_voice_translate.core.types import ComputeMode, SupportedLanguage, TranslationEngineType, TranslationResult
from window_voice_translate.engines.base import TranslationEngine
from window_voice_translate.models.catalog import NLLB_200_ID
from window_voice_translate.models.manager import ModelManager

_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]")


def _detect_flores_source(text: str, source: SupportedLanguage) -> str:
    if source.flores_code is not None:
        return source.flores_code
    if contains_hangul(text):
        return "kor_Hang"
    if _KANA_RE.search(text):
        return "jpn_Jpan"
    if _CJK_RE.search(text):
        return "zho_Hans"
    return "eng_Latn"


class NllbTranslationEngine(TranslationEngine):
    engine_type = TranslationEngineType.NLLB_FAST

    def __init__(self, model_manager: ModelManager) -> None:
        self._model_manager = model_manager
        self._lock = threading.Lock()
        self._translator = None
        self._sp: spm.SentencePieceProcessor | None = None
        self._loaded_key: tuple[str, str] | None = None

    def _resolve_device(self, compute_mode: ComputeMode) -> str:
        if compute_mode == ComputeMode.GPU_CUDA:
            cuda_ok, _ = is_cuda_available()
            if cuda_ok:
                return "cuda"
        # In AUTO_HYBRID and CPU_ONLY, run NLLB on CPU to reserve VRAM for Whisper/LLM
        return "cpu"

    def initialize(
        self,
        source: SupportedLanguage,
        target: SupportedLanguage,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> None:
        configure_environment()
        with self._lock:
            model_dir = self._model_manager.resolve_model_path(NLLB_200_ID)
            if not model_dir:
                raise RuntimeError(
                    "NLLB-200 (CTranslate2) not downloaded. Open Models tab to download it."
                )

            device = self._resolve_device(compute_mode)
            key = (str(model_dir), device)
            if self._translator is not None and self._sp is not None and self._loaded_key == key:
                return

            import ctranslate2

            sp = spm.SentencePieceProcessor()
            sp.load(str(Path(model_dir) / "sentencepiece.bpe.model"))

            self._translator = ctranslate2.Translator(
                str(model_dir),
                device=device,
                compute_type="int8",
                intra_threads=4,
            )
            self._sp = sp
            self._loaded_key = key

    def translate(
        self,
        text: str,
        source: SupportedLanguage,
        target: SupportedLanguage,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> TranslationResult:
        trimmed = text.strip()
        if not trimmed:
            return TranslationResult(text="", latency_ms=0)

        src_code = _detect_flores_source(trimmed, source)
        tgt_code = target.flores_code or "eng_Latn"
        if src_code == tgt_code:
            return TranslationResult(text=trimmed, latency_ms=0)

        self.initialize(source, target, compute_mode)
        with self._lock:
            assert self._translator is not None and self._sp is not None
            t0 = time.perf_counter_ns()
            pieces = self._sp.encode(trimmed, out_type=str)
            src_tokens = [src_code, *pieces, "</s>"]
            results = self._translator.translate_batch(
                [src_tokens],
                target_prefix=[[tgt_code]],
                beam_size=1,
                max_decoding_length=256,
            )
            hyp = results[0].hypotheses[0]
            if hyp and hyp[0] == tgt_code:
                hyp = hyp[1:]
            decoded = self._sp.decode(hyp).strip()
            latency_ms = int((time.perf_counter_ns() - t0) // 1_000_000)
            return TranslationResult(text=decoded, latency_ms=latency_ms)

    @property
    def is_loaded(self) -> bool:
        return self._translator is not None

    @property
    def runtime_device(self) -> str:
        if self._translator is None or not self._loaded_key:
            return "OFF"
        return "GPU" if self._loaded_key[1] == "cuda" else "CPU"

    def release(self) -> None:
        with self._lock:
            self._translator = None
            self._sp = None
            self._loaded_key = None
