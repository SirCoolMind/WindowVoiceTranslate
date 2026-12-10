"""Decoupled Audio Capture -> Silero VAD -> Bounded Queue -> STT -> Translation pipeline."""

from __future__ import annotations

import gc
import logging
import queue
import threading
from dataclasses import replace

import numpy as np
import psutil
from PySide6.QtCore import QObject, Signal

from window_voice_translate.audio.capture import TARGET_SAMPLE_RATE, AudioCaptureWorker
from window_voice_translate.audio.vad import VadSegmenter, normalize_segment
from window_voice_translate.core.romanizer import contains_hangul, romanize
from window_voice_translate.core.settings import SettingsRepository
from window_voice_translate.core.transcript_store import TranscriptStore
from window_voice_translate.core.types import (
    AppSettings,
    AudioSourceMode,
    LlmBackend,
    PipelineState,
    RuntimeResourceSnapshot,
    SttEngineType,
    SubtitleItem,
    SupportedLanguage,
    TranslationEngineType,
)
from window_voice_translate.engines.base import SttEngine, TranslationEngine
from window_voice_translate.engines.stt_sensevoice import SenseVoiceSttEngine
from window_voice_translate.engines.stt_whisper import WhisperSttEngine
from window_voice_translate.engines.stt_zipformer import ZipformerKoreanSttEngine
from window_voice_translate.engines.tr_llm import LocalLlmTranslationEngine
from window_voice_translate.engines.tr_nllb import NllbTranslationEngine
from window_voice_translate.models.manager import ModelManager

logger = logging.getLogger(__name__)
_MAX_OVERLAY_HISTORY = 60


class TranslationPipeline(QObject):
    state_changed = Signal(object)  # PipelineState
    transcript_added = Signal(object)  # TranscriptEntry

    def __init__(
        self,
        settings_repo: SettingsRepository,
        model_manager: ModelManager,
        transcript_store: TranscriptStore,
    ) -> None:
        super().__init__()
        self.settings_repo = settings_repo
        self.model_manager = model_manager
        self.transcript_store = transcript_store

        self.stt_engines: dict[SttEngineType, SttEngine] = {
            SttEngineType.SENSE_VOICE: SenseVoiceSttEngine(model_manager),
            SttEngineType.ZIPFORMER_KO: ZipformerKoreanSttEngine(model_manager),
            SttEngineType.WHISPER_SMALL: WhisperSttEngine(SttEngineType.WHISPER_SMALL, model_manager),
            SttEngineType.WHISPER_TURBO: WhisperSttEngine(SttEngineType.WHISPER_TURBO, model_manager),
        }
        self.translation_engines: dict[TranslationEngineType, TranslationEngine] = {
            TranslationEngineType.NLLB_FAST: NllbTranslationEngine(model_manager),
            TranslationEngineType.LOCAL_LLM: LocalLlmTranslationEngine(model_manager, settings_repo),
        }

        self._lock = threading.RLock()
        self._state = PipelineState()
        self._next_sub_id = 1
        self._capture_worker: AudioCaptureWorker | None = None
        self._vad: VadSegmenter | None = None
        self._segment_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
        self._consumer_thread: threading.Thread | None = None
        self._stop_consumer = threading.Event()
        self._latest_settings = settings_repo.get()
        self._proc = psutil.Process()
        self._proc.cpu_percent(interval=None)
        self._cpu_count = max(1, psutil.cpu_count(logical=True) or 1)

        settings_repo.subscribe(self._on_settings_changed)

    def get_state(self) -> PipelineState:
        with self._lock:
            return replace(self._state, subtitles=list(self._state.subtitles))

    def _emit_state(self, **changes: object) -> None:
        with self._lock:
            for k, v in changes.items():
                setattr(self._state, k, v)
            snap = replace(self._state, subtitles=list(self._state.subtitles))
        self.state_changed.emit(snap)

    def _on_settings_changed(self, new_settings: AppSettings) -> None:
        old = self._latest_settings
        self._latest_settings = new_settings
        if old.overlay_max_utterances != new_settings.overlay_max_utterances:
            self._emit_state()

        if (
            old.stt_engine != new_settings.stt_engine
            or old.translation_engine != new_settings.translation_engine
            or old.compute_mode != new_settings.compute_mode
            or old.llm_backend != new_settings.llm_backend
        ):
            self.unload_inactive_engines(
                keep_stt=new_settings.stt_engine,
                keep_tr=new_settings.translation_engine,
                force_reload_tr=(
                    old.compute_mode != new_settings.compute_mode
                    or old.llm_backend != new_settings.llm_backend
                ),
                force_reload_stt=(old.compute_mode != new_settings.compute_mode),
            )

        restart_needed = (
            self._state.is_overlay_active
            and not self._state.is_paused
            and (
                old.audio_source != new_settings.audio_source
                or old.output_device_index != new_settings.output_device_index
                or old.input_device_index != new_settings.input_device_index
                or old.target_app_pid != new_settings.target_app_pid
                or old.stt_engine != new_settings.stt_engine
                or old.compute_mode != new_settings.compute_mode
                or old.vad_min_silence_sec != new_settings.vad_min_silence_sec
                or old.vad_max_chunk_sec != new_settings.vad_max_chunk_sec
            )
        )
        if restart_needed:
            self._restart_workers()

    def start_session(self) -> None:
        self._latest_settings = self.settings_repo.get()
        self._emit_state(
            is_overlay_active=True,
            is_paused=False,
            error_message=None,
            is_silence_warning=False,
        )
        self._restart_workers()

    def stop_session(self) -> None:
        self._stop_workers()
        self._release_all_engines()
        self._emit_state(
            is_overlay_active=False,
            is_listening=False,
            is_paused=False,
            status_message="Stopped",
            is_silence_warning=False,
            queue_depth=0,
        )

    def unload_inactive_engines(
        self,
        keep_stt: SttEngineType | None,
        keep_tr: TranslationEngineType | None,
        force_reload_stt: bool = False,
        force_reload_tr: bool = False,
    ) -> None:
        released = False
        for eng_type, eng in self.stt_engines.items():
            if eng_type != keep_stt or force_reload_stt:
                if eng.is_loaded:
                    eng.release()
                    released = True
        for tr_type, tr in self.translation_engines.items():
            if tr_type != keep_tr or force_reload_tr:
                if tr.is_loaded:
                    tr.release()
                    released = True
        if released:
            gc.collect()

    def unload_all_models(self) -> None:
        self._stop_workers()
        self._release_all_engines()
        with self._lock:
            overlay_active = self._state.is_overlay_active
        self._emit_state(
            is_listening=False,
            is_paused=overlay_active,
            status_message="Paused (Models unloaded)" if overlay_active else "Idle (Models unloaded)",
            is_silence_warning=False,
            queue_depth=0,
        )

    def _release_all_engines(self) -> None:
        for eng in self.stt_engines.values():
            eng.release()
        for tr in self.translation_engines.values():
            tr.release()
        gc.collect()

    def get_runtime_snapshot(self) -> RuntimeResourceSnapshot:
        s = self.settings_repo.get()
        with self._lock:
            is_listening = self._state.is_listening

        active_stt = self.stt_engines[s.stt_engine]
        stt_on = active_stt.is_loaded
        stt_dev = active_stt.runtime_device

        if s.translation_engine == TranslationEngineType.WHISPER_DIRECT:
            if s.stt_engine.is_whisper:
                tr_on = stt_on
                tr_dev = stt_dev if stt_on else "OFF"
                tr_name = "Whisper->EN"
            else:
                # Falls back to NLLB when non-Whisper STT is selected
                nllb = self.translation_engines[TranslationEngineType.NLLB_FAST]
                tr_on = nllb.is_loaded
                tr_dev = nllb.runtime_device
                tr_name = "NLLB (Fallback)"
        elif s.translation_engine == TranslationEngineType.NLLB_FAST:
            nllb = self.translation_engines[TranslationEngineType.NLLB_FAST]
            tr_on = nllb.is_loaded
            tr_dev = nllb.runtime_device
            tr_name = "NLLB-200"
        else:
            llm = self.translation_engines[TranslationEngineType.LOCAL_LLM]
            if s.llm_backend == LlmBackend.MANAGED_LLAMA:
                tr_on = llm.is_loaded
                tr_dev = llm.runtime_device
                tr_name = "llama.cpp"
            else:
                tr_on = is_listening
                tr_dev = "API"
                tr_name = {
                    LlmBackend.LM_STUDIO: "LM Studio",
                    LlmBackend.OLLAMA: "Ollama",
                    LlmBackend.CUSTOM_API: "Custom API",
                }.get(s.llm_backend, "API")

        any_loaded = any(e.is_loaded for e in self.stt_engines.values()) or any(
            t.is_loaded for t in self.translation_engines.values()
        )

        rss_bytes = 0
        cpu_pct = 0.0
        try:
            rss_bytes = self._proc.memory_info().rss
            cpu_pct = self._proc.cpu_percent(interval=None) / self._cpu_count
        except psutil.Error:
            pass

        llm_eng = self.translation_engines.get(TranslationEngineType.LOCAL_LLM)
        if isinstance(llm_eng, LocalLlmTranslationEngine) and llm_eng.server_pid:
            try:
                child = psutil.Process(llm_eng.server_pid)
                rss_bytes += child.memory_info().rss
            except psutil.Error:
                pass

        return RuntimeResourceSnapshot(
            stt_name=s.stt_engine.short_name,
            stt_is_on=stt_on,
            stt_device=stt_dev,
            tr_name=tr_name,
            tr_is_on=tr_on,
            tr_device=tr_dev,
            any_local_model_loaded=any_loaded,
            app_ram_mb=rss_bytes / (1024 * 1024),
            app_cpu_percent=max(0.0, min(100.0, cpu_pct)),
        )

    def toggle_pause(self) -> bool:
        with self._lock:
            next_paused = not self._state.is_paused
        if next_paused:
            self._stop_workers()
            self._emit_state(
                is_paused=True,
                is_listening=False,
                status_message="Paused",
                queue_depth=0,
            )
        else:
            self._emit_state(is_paused=False, error_message=None)
            self._restart_workers()
        return next_paused

    def cycle_stt_engine(self) -> SttEngineType:
        order = list(SttEngineType)
        cur = self.settings_repo.get().stt_engine
        nxt = order[(order.index(cur) + 1) % len(order)]
        self.settings_repo.update(stt_engine=nxt)
        return nxt

    def cycle_translation_engine(self) -> TranslationEngineType:
        order = list(TranslationEngineType)
        cur = self.settings_repo.get().translation_engine
        nxt = order[(order.index(cur) + 1) % len(order)]
        self.settings_repo.update(translation_engine=nxt)
        return nxt

    def cycle_audio_source(self) -> AudioSourceMode:
        order = list(AudioSourceMode)
        cur = self.settings_repo.get().audio_source
        nxt = order[(order.index(cur) + 1) % len(order)]
        self.settings_repo.update(audio_source=nxt)
        return nxt

    def switch_to_mic(self) -> None:
        self.settings_repo.update(audio_source=AudioSourceMode.MICROPHONE)

    def clear_subtitles(self) -> None:
        with self._lock:
            self._state.subtitles = []
            self._state.stt_latency_ms = 0
            self._state.translation_latency_ms = 0
            self._state.error_message = None
            snap = replace(self._state, subtitles=[])
        self.state_changed.emit(snap)

    def release(self) -> None:
        self._stop_workers()
        for eng in self.stt_engines.values():
            eng.release()
        for tr in self.translation_engines.values():
            tr.release()

    def _stop_workers(self) -> None:
        self._stop_consumer.set()
        if self._capture_worker is not None:
            self._capture_worker.stop()
            self._capture_worker.join(timeout=2.0)
            self._capture_worker = None
        if self._consumer_thread is not None:
            self._consumer_thread.join(timeout=2.0)
            self._consumer_thread = None
        while not self._segment_queue.empty():
            try:
                self._segment_queue.get_nowait()
            except queue.Empty:
                break
        if self._vad is not None:
            self._vad.release()
            self._vad = None

    def _restart_workers(self) -> None:
        self._stop_workers()
        settings = self.settings_repo.get()
        self._latest_settings = settings

        silero_path = self.model_manager.resolve_silero_vad_path()
        self._vad = VadSegmenter(
            silero_model_path=silero_path,
            min_silence_duration_sec=settings.vad_min_silence_sec,
            max_speech_duration_sec=settings.vad_max_chunk_sec,
            sample_rate=TARGET_SAMPLE_RATE,
        )

        self._stop_consumer.clear()
        self._consumer_thread = threading.Thread(
            target=self._consumer_loop,
            daemon=True,
            name="SttTranslationWorker",
        )
        self._consumer_thread.start()

        self._capture_worker = AudioCaptureWorker(
            mode=settings.audio_source,
            on_chunk=self._on_audio_chunk,
            on_silence_warning=lambda w: self._emit_state(is_silence_warning=w),
            on_error=self._on_capture_error,
            output_device_index=settings.output_device_index,
            input_device_index=settings.input_device_index,
            target_app_pid=settings.target_app_pid,
        )
        self._capture_worker.start()

        vad_label = "Silero VAD" if self._vad.is_using_silero else "Energy VAD"
        self._emit_state(
            is_listening=True,
            is_using_silero_vad=self._vad.is_using_silero,
            status_message=f"Listening ({settings.audio_source.short_label} • {vad_label})",
            error_message=None,
        )

    def _on_audio_chunk(self, chunk_16k: np.ndarray) -> None:
        vad = self._vad
        if vad is None:
            return
        segments = vad.accept_samples(chunk_16k)
        for seg in segments:
            if self._segment_queue.full():
                try:
                    self._segment_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._segment_queue.put_nowait(seg)
            except queue.Full:
                pass
        if segments:
            self._emit_state(queue_depth=self._segment_queue.qsize())

    def _on_capture_error(self, message: str) -> None:
        self._emit_state(
            is_listening=False,
            error_message=message,
            status_message="Audio Error",
        )

    def _consumer_loop(self) -> None:
        # Warm up active STT engine on consumer start so errors surface immediately
        try:
            init_settings = self._latest_settings
            self.unload_inactive_engines(
                keep_stt=init_settings.stt_engine,
                keep_tr=init_settings.translation_engine,
            )
            stt = self.stt_engines[init_settings.stt_engine]
            direct_to_en = (
                init_settings.translation_engine == TranslationEngineType.WHISPER_DIRECT
                and init_settings.stt_engine.is_whisper
            )
            self._emit_state(status_message=f"Loading {init_settings.stt_engine.short_name}...")
            stt.initialize(init_settings.source_language, direct_to_en, init_settings.compute_mode)
            vad_label = "Silero VAD" if (self._vad and self._vad.is_using_silero) else "Energy VAD"
            self._emit_state(
                is_listening=True,
                status_message=f"Listening ({init_settings.audio_source.short_label} • {vad_label})",
                error_message=None,
            )
        except Exception as exc:
            self._emit_state(
                is_listening=False,
                error_message=str(exc),
                status_message="Engine Error",
            )
            return

        while not self._stop_consumer.is_set():
            try:
                raw_segment = self._segment_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            self._emit_state(queue_depth=self._segment_queue.qsize())
            segment = normalize_segment(raw_segment)
            current = self._latest_settings
            direct_to_en = (
                current.translation_engine == TranslationEngineType.WHISPER_DIRECT
                and current.stt_engine.is_whisper
            )
            active_stt = self.stt_engines[current.stt_engine]

            try:
                stt_res = active_stt.transcribe(
                    samples=segment,
                    sample_rate=TARGET_SAMPLE_RATE,
                    language=current.source_language,
                    direct_to_english=direct_to_en,
                    compute_mode=current.compute_mode,
                )
            except Exception as exc:
                self._emit_state(error_message=str(exc))
                continue

            if not stt_res.text:
                continue

            self._handle_stt_result(
                original_text=stt_res.text,
                stt_latency_ms=stt_res.latency_ms,
                already_translated=stt_res.already_translated_to_english,
                stt_warning=stt_res.warning,
                settings=current,
            )

    def _upsert_subtitle(self, item: SubtitleItem, _max_items: int, stt_ms: int, tr_ms: int, err: str | None) -> None:
        with self._lock:
            subs = [s for s in self._state.subtitles if s.id != item.id]
            subs.append(item)
            self._state.subtitles = subs[-_MAX_OVERLAY_HISTORY:]
            self._state.stt_latency_ms = stt_ms
            self._state.translation_latency_ms = tr_ms
            self._state.error_message = err
            snap = replace(self._state, subtitles=list(self._state.subtitles))
        self.state_changed.emit(snap)

    def _handle_stt_result(
        self,
        original_text: str,
        stt_latency_ms: int,
        already_translated: bool,
        stt_warning: str | None,
        settings: AppSettings,
    ) -> None:
        with self._lock:
            sub_id = self._next_sub_id
            self._next_sub_id += 1

        if already_translated:
            item = SubtitleItem(
                id=sub_id,
                original_text="(Whisper Direct -> English)",
                romanized_text="",
                translated_text=original_text,
                stt_latency_ms=stt_latency_ms,
                translation_latency_ms=0,
            )
            self._upsert_subtitle(item, settings.overlay_max_utterances, stt_latency_ms, 0, stt_warning)
            entry = self.transcript_store.add(
                original_text="",
                romanized_text="",
                translated_text=original_text,
                stt_engine=settings.stt_engine,
                translation_engine=TranslationEngineType.WHISPER_DIRECT,
                stt_latency_ms=stt_latency_ms,
                translation_latency_ms=0,
                audio_source=settings.audio_source,
            )
            self.transcript_added.emit(entry)
            return

        rom = romanize(original_text) if contains_hangul(original_text) else ""
        # Show Hangul + Romanization immediately while translation runs
        pending_item = SubtitleItem(
            id=sub_id,
            original_text=original_text,
            romanized_text=rom,
            translated_text="...",
            stt_latency_ms=stt_latency_ms,
            translation_latency_ms=0,
        )
        self._upsert_subtitle(pending_item, settings.overlay_max_utterances, stt_latency_ms, 0, stt_warning)

        eff_tr_type = settings.translation_engine
        fallback_note = stt_warning
        if eff_tr_type == TranslationEngineType.WHISPER_DIRECT and not settings.stt_engine.is_whisper:
            eff_tr_type = TranslationEngineType.NLLB_FAST
            fallback_note = "Whisper Direct requires Whisper STT; used NLLB fallback."

        translator = self.translation_engines.get(eff_tr_type)
        if translator is None:
            return

        try:
            tr_res = translator.translate(
                original_text,
                settings.source_language,
                settings.target_language,
                compute_mode=settings.compute_mode,
            )
            done_item = SubtitleItem(
                id=sub_id,
                original_text=original_text,
                romanized_text=rom,
                translated_text=tr_res.text,
                stt_latency_ms=stt_latency_ms,
                translation_latency_ms=tr_res.latency_ms,
            )
            self._upsert_subtitle(
                done_item,
                settings.overlay_max_utterances,
                stt_latency_ms,
                tr_res.latency_ms,
                fallback_note,
            )
            entry = self.transcript_store.add(
                original_text=original_text,
                romanized_text=rom,
                translated_text=tr_res.text,
                stt_engine=settings.stt_engine,
                translation_engine=eff_tr_type,
                stt_latency_ms=stt_latency_ms,
                translation_latency_ms=tr_res.latency_ms,
                audio_source=settings.audio_source,
            )
            self.transcript_added.emit(entry)
        except Exception as exc:
            err_item = SubtitleItem(
                id=sub_id,
                original_text=original_text,
                romanized_text=rom,
                translated_text=original_text,
                stt_latency_ms=stt_latency_ms,
                translation_latency_ms=0,
            )
            self._upsert_subtitle(
                err_item,
                settings.overlay_max_utterances,
                stt_latency_ms,
                0,
                str(exc),
            )
