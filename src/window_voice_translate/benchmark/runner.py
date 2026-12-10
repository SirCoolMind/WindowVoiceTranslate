"""Test Lab benchmark runner across downloaded STT and Translation engines."""

from __future__ import annotations

import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from window_voice_translate import ASSETS_DIR
from window_voice_translate.audio.capture import TARGET_SAMPLE_RATE, resample_to_16k_mono
from window_voice_translate.benchmark.metrics import character_accuracy_percent
from window_voice_translate.core.romanizer import contains_hangul, romanize
from window_voice_translate.core.settings import SettingsRepository
from window_voice_translate.core.types import (
    ComputeMode,
    LlmBackend,
    SttEngineType,
    SupportedLanguage,
    TranslationEngineType,
)
from window_voice_translate.engines.stt_sensevoice import SenseVoiceSttEngine
from window_voice_translate.engines.stt_whisper import WhisperSttEngine
from window_voice_translate.engines.stt_zipformer import ZipformerKoreanSttEngine
from window_voice_translate.engines.tr_llm import LocalLlmTranslationEngine
from window_voice_translate.engines.tr_nllb import NllbTranslationEngine
from window_voice_translate.models.catalog import LLAMA_SERVER_ID, NLLB_200_ID
from window_voice_translate.models.manager import ModelManager


@dataclass(frozen=True, slots=True)
class BenchmarkClip:
    id: str
    filename: str
    title: str
    category: str
    expected_korean: str | None


@dataclass(slots=True)
class TranslationComparison:
    engine_label: str
    translated_text: str
    latency_ms: int
    error: str | None = None


@dataclass(slots=True)
class ClipBenchmarkResult:
    clip: BenchmarkClip
    duration_ms: int
    recognized_text: str
    romanized_text: str
    accuracy_percent: float | None
    stt_latency_ms: int
    translations: list[TranslationComparison] = field(default_factory=list)
    error: str | None = None


@dataclass(slots=True)
class EngineBenchmarkSummary:
    engine: SttEngineType
    average_accuracy_percent: float
    average_stt_latency_ms: int
    clip_results: list[ClipBenchmarkResult]


DEFAULT_CLIPS: tuple[BenchmarkClip, ...] = (
    BenchmarkClip(
        id="ko_casual_idol",
        filename="ko_casual_idol.wav",
        title="Casual Idol / Weverse",
        category="1.0x Normal",
        expected_korean="여러분 오늘 방송 와줘서 진짜 고마워요 밥은 다 먹었어요",
    ),
    BenchmarkClip(
        id="ko_fast_stream",
        filename="ko_fast_stream.wav",
        title="Fast Twitch / YouTube",
        category="1.28x Fast",
        expected_korean="아니 잠깐만요 이거 진짜 말이 안 되잖아요 방금 보셨어요 미쳤다 진짜",
    ),
    BenchmarkClip(
        id="ko_slang_swear",
        filename="ko_slang_swear.wav",
        title="Slang & Swearing (씨발/개빡)",
        category="1.15x Casual",
        expected_korean="아 씨발 진짜 개빡치네 왜 자꾸 죽는 거야 미친 거 아니야",
    ),
    BenchmarkClip(
        id="ko_native",
        filename="ko_native.wav",
        title="Native Human Speaker",
        category="Real Voice",
        expected_korean=None,
    ),
)


def read_wav_16k_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM16 WAV file into float32 16kHz mono array and duration_ms."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    samples = resample_to_16k_mono(arr, rate, channels)
    duration_ms = int((samples.size / float(TARGET_SAMPLE_RATE)) * 1000)
    return samples, duration_ms


class BenchmarkRunner:
    def __init__(
        self,
        model_manager: ModelManager,
        settings_repo: SettingsRepository,
        audio_dir: Path | None = None,
    ) -> None:
        self.model_manager = model_manager
        self.settings_repo = settings_repo
        self.audio_dir = audio_dir or (ASSETS_DIR / "test_audio")
        self.clips = list(DEFAULT_CLIPS)

    def _build_stt_engines(self) -> dict[SttEngineType, object]:
        return {
            SttEngineType.SENSE_VOICE: SenseVoiceSttEngine(self.model_manager),
            SttEngineType.ZIPFORMER_KO: ZipformerKoreanSttEngine(self.model_manager),
            SttEngineType.WHISPER_SMALL: WhisperSttEngine(SttEngineType.WHISPER_SMALL, self.model_manager),
            SttEngineType.WHISPER_TURBO: WhisperSttEngine(SttEngineType.WHISPER_TURBO, self.model_manager),
        }

    def run(
        self,
        translation_mode: str = "compare_all",
        compute_mode: ComputeMode | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> list[EngineBenchmarkSummary]:
        """Run all downloaded STT engines across the 4 Korean clips.

        translation_mode: "compare_all", "nllb_fast", "whisper_direct", or "local_llm"
        """
        settings = self.settings_repo.get()
        eff_compute = compute_mode or settings.compute_mode

        downloaded_stt = [
            eng
            for eng in SttEngineType
            if self.model_manager.is_model_ready(eng.model_id)
        ]
        if not downloaded_stt:
            raise RuntimeError("No STT models downloaded yet. Open Models tab to download SenseVoice first.")

        if progress_cb:
            progress_cb(f"Loading {len(self.clips)} Korean test clips...")
        loaded_audio = [
            (clip, *read_wav_16k_mono(self.audio_dir / clip.filename))
            for clip in self.clips
        ]

        nllb_ready = self.model_manager.is_model_ready(NLLB_200_ID)
        llm_ready = (settings.llm_backend != LlmBackend.MANAGED_LLAMA) or (
            self.model_manager.is_model_ready(LLAMA_SERVER_ID)
            and self.model_manager.resolve_llm_gguf(settings.llm_model_id, settings.llm_custom_gguf_path) is not None
        )

        nllb_engine = NllbTranslationEngine(self.model_manager) if nllb_ready else None
        llm_engine = LocalLlmTranslationEngine(self.model_manager, self.settings_repo) if llm_ready else None

        stt_map = self._build_stt_engines()
        summaries: list[EngineBenchmarkSummary] = []

        try:
            for stt_type in downloaded_stt:
                stt = stt_map[stt_type]
                if progress_cb:
                    progress_cb(f"Initializing {stt_type.display_name}...")
                try:
                    stt.initialize(SupportedLanguage.KOREAN, False, eff_compute)
                except Exception as exc:
                    clip_errs = [
                        ClipBenchmarkResult(
                            clip=clip,
                            duration_ms=dur,
                            recognized_text="",
                            romanized_text="",
                            accuracy_percent=0.0 if clip.expected_korean else None,
                            stt_latency_ms=0,
                            error=str(exc),
                        )
                        for clip, _samples, dur in loaded_audio
                    ]
                    summaries.append(EngineBenchmarkSummary(stt_type, 0.0, 0, clip_errs))
                    continue

                clip_results: list[ClipBenchmarkResult] = []
                for clip, samples, dur in loaded_audio:
                    if progress_cb:
                        progress_cb(f"Testing {stt_type.short_name}: {clip.title}...")
                    try:
                        stt_out = stt.transcribe(
                            samples,
                            TARGET_SAMPLE_RATE,
                            SupportedLanguage.KOREAN,
                            direct_to_english=False,
                            compute_mode=eff_compute,
                        )
                        acc = (
                            character_accuracy_percent(clip.expected_korean, stt_out.text)
                            if clip.expected_korean
                            else None
                        )
                        rom = romanize(stt_out.text) if contains_hangul(stt_out.text) else ""
                        tr_list: list[TranslationComparison] = []

                        if stt_out.text:
                            want_nllb = translation_mode in ("compare_all", TranslationEngineType.NLLB_FAST.value)
                            want_llm = translation_mode in ("compare_all", TranslationEngineType.LOCAL_LLM.value)
                            want_direct = translation_mode in ("compare_all", TranslationEngineType.WHISPER_DIRECT.value)

                            if want_nllb and nllb_engine is not None:
                                try:
                                    r = nllb_engine.translate(
                                        stt_out.text,
                                        SupportedLanguage.KOREAN,
                                        settings.target_language,
                                        eff_compute,
                                    )
                                    tr_list.append(TranslationComparison("NLLB-200", r.text, r.latency_ms))
                                except Exception as exc:
                                    tr_list.append(TranslationComparison("NLLB-200", "", 0, str(exc)))

                            if want_direct and stt_type.is_whisper:
                                try:
                                    d_out = stt.transcribe(
                                        samples,
                                        TARGET_SAMPLE_RATE,
                                        SupportedLanguage.KOREAN,
                                        direct_to_english=True,
                                        compute_mode=eff_compute,
                                    )
                                    tr_list.append(
                                        TranslationComparison(
                                            "Whisper->EN",
                                            d_out.text,
                                            d_out.latency_ms,
                                            error=d_out.warning,
                                        )
                                    )
                                except Exception as exc:
                                    tr_list.append(TranslationComparison("Whisper->EN", "", 0, str(exc)))

                            if want_llm and llm_engine is not None:
                                try:
                                    r = llm_engine.translate(
                                        stt_out.text,
                                        SupportedLanguage.KOREAN,
                                        settings.target_language,
                                        eff_compute,
                                    )
                                    tr_list.append(TranslationComparison("Local LLM", r.text, r.latency_ms))
                                except Exception as exc:
                                    tr_list.append(TranslationComparison("Local LLM", "", 0, str(exc)))

                        clip_results.append(
                            ClipBenchmarkResult(
                                clip=clip,
                                duration_ms=dur,
                                recognized_text=stt_out.text,
                                romanized_text=rom,
                                accuracy_percent=acc,
                                stt_latency_ms=stt_out.latency_ms,
                                translations=tr_list,
                            )
                        )
                    except Exception as exc:
                        clip_results.append(
                            ClipBenchmarkResult(
                                clip=clip,
                                duration_ms=dur,
                                recognized_text="",
                                romanized_text="",
                                accuracy_percent=0.0 if clip.expected_korean else None,
                                stt_latency_ms=0,
                                error=str(exc),
                            )
                        )

                scored = [r.accuracy_percent for r in clip_results if r.accuracy_percent is not None]
                avg_acc = sum(scored) / len(scored) if scored else 0.0
                avg_lat = int(sum(r.stt_latency_ms for r in clip_results) / max(1, len(clip_results)))
                summaries.append(
                    EngineBenchmarkSummary(
                        engine=stt_type,
                        average_accuracy_percent=avg_acc,
                        average_stt_latency_ms=avg_lat,
                        clip_results=clip_results,
                    )
                )
                stt.release()
        finally:
            for eng in stt_map.values():
                eng.release()
            if nllb_engine is not None:
                nllb_engine.release()
            if llm_engine is not None:
                llm_engine.release()

        summaries.sort(key=lambda s: s.average_accuracy_percent, reverse=True)
        return summaries
