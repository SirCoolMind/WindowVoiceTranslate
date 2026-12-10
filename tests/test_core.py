"""Core unit tests for WindowVoiceTranslate."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from window_voice_translate.audio.vad import normalize_segment
from window_voice_translate.benchmark.metrics import character_accuracy_percent, normalize_korean
from window_voice_translate.core.romanizer import contains_hangul, romanize
from window_voice_translate.core.settings import SettingsRepository
from window_voice_translate.core.transcript_store import TranscriptStore
from window_voice_translate.core.types import SupportedLanguage
from window_voice_translate.engines.tr_llm import (
    _build_system_prompt,
    clean_llm_output,
    normalize_openai_base_url,
)
from window_voice_translate.models.catalog import (
    ALL_MODELS,
    MODEL_BY_ID,
    SENSEVOICE_ID,
    WHISPER_SMALL_ID,
)
from window_voice_translate.models.manager import DownloadCancelled, ModelManager


def test_romanizer_liaison_rules() -> None:
    assert contains_hangul("먹었어요")
    assert not contains_hangul("hello world")
    assert romanize("먹었어요") == "meogeosseoyo"
    assert romanize("한국어") == "hangugeo"
    assert romanize("몰라") == "molla"
    assert romanize("좋아") == "joa"


def test_accuracy_metrics() -> None:
    assert normalize_korean("  안녕, 하세요! ") == "안녕하세요"
    assert character_accuracy_percent("안녕하세요", "안녕 하세요!") == 100.0
    assert character_accuracy_percent("abcdef", "abc") == 50.0
    assert character_accuracy_percent("가나다", "") == 0.0


def test_normalize_segment() -> None:
    # Near-silent segment should pass through unboosted
    silent = np.full(160, 0.001, dtype=np.float32)
    out_silent = normalize_segment(silent)
    assert np.allclose(out_silent, silent)

    # Quiet speech should boost toward 0.85 capped at 6.0x
    quiet = np.array([0.05, -0.05, 0.02], dtype=np.float32)
    out_quiet = normalize_segment(quiet)
    assert np.isclose(np.max(np.abs(out_quiet)), 0.30, atol=1e-4)

    # Loud speech >= 0.75 should stay unchanged
    loud = np.array([0.8, -0.4], dtype=np.float32)
    out_loud = normalize_segment(loud)
    assert np.allclose(out_loud, loud)


def test_sensevoice_uses_2024_07_17_archive() -> None:
    sv = MODEL_BY_ID[SENSEVOICE_ID]
    assert sv.url is not None
    assert "2024-07-17" in sv.url
    assert "2025-09-09" not in sv.url
    assert len(ALL_MODELS) == 9


def test_openai_url_normalization() -> None:
    assert normalize_openai_base_url("http://localhost:1234") == "http://localhost:1234/v1"
    assert normalize_openai_base_url("http://localhost:1234/") == "http://localhost:1234/v1"
    assert normalize_openai_base_url("http://localhost:1234/v1") == "http://localhost:1234/v1"
    assert normalize_openai_base_url("http://localhost:1234/v1/chat/completions") == "http://localhost:1234/v1"
    assert normalize_openai_base_url("http://127.0.0.1:11434/v1/models") == "http://127.0.0.1:11434/v1"


def test_llm_prompt_and_think_tag_cleaning() -> None:
    prompt = _build_system_prompt(SupportedLanguage.KOREAN, SupportedLanguage.ENGLISH, uncensored_slang=True)
    assert "Korean" in prompt
    assert "English" in prompt
    raw = '<think>hmm translating slang</think>\n"Ah fuck, this is so annoying"\n'
    assert clean_llm_output(raw) == "Ah fuck, this is so annoying"


def test_download_cancel_no_crash(tmp_path: Path, monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from window_voice_translate.ui.dashboard import DashboardWindow

    app = QApplication.instance() or QApplication([])
    sr = SettingsRepository(tmp_path / "config.json")
    mm = ModelManager(tmp_path / "models")
    ts = TranscriptStore()

    def slow_download(model_id, progress_cb=None, cancel_event=None, llama_cpu_fallback=False):
        total = 3_000_000_000  # > 2 GB to verify no 32-bit int signal overflow
        for step in range(40):
            if cancel_event and cancel_event.is_set():
                raise DownloadCancelled("Download cancelled")
            if progress_cb:
                progress_cb(step * 50_000_000, total, "Downloading...")
            time.sleep(0.01)
        return tmp_path

    monkeypatch.setattr(mm, "download_model", slow_download)
    dash = DashboardWindow(sr, mm, ts)

    for _cycle in range(3):
        dash._start_download(WHISPER_SMALL_ID)
        for _ in range(8):
            app.processEvents()
            time.sleep(0.01)
        dash._cancel_download(WHISPER_SMALL_ID)

        deadline = time.monotonic() + 5.0
        while dash._download_tasks and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

        assert not dash._download_tasks

    dash.close()
    app.processEvents()


def test_overlay_history_clear_and_resize_edges(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtWidgets import QApplication
    from window_voice_translate.core.types import SubtitleItem
    from window_voice_translate.engines.pipeline import TranslationPipeline
    from window_voice_translate.ui.overlay import OverlayWindow

    app = QApplication.instance() or QApplication([])
    sr = SettingsRepository(tmp_path / "config.json")
    mm = ModelManager(tmp_path / "models")
    ts = TranscriptStore()
    pl = TranslationPipeline(sr, mm, ts)

    for i in range(1, 6):
        pl._upsert_subtitle(
            SubtitleItem(i, f"한국어 문장 {i}", f"hangugeo munjang {i}", f"Translated line {i}", 120, 45),
            2,
            120,
            45,
            None,
        )
    assert len(pl.get_state().subtitles) == 5

    ov = OverlayWindow(sr.get())
    ov.resize(860, 240)
    ov.apply_state(pl.get_state())
    app.processEvents()
    assert ov.btn_clear.isEnabled()

    # Check 8-direction resize hit testing
    assert ov._hit_test_edges(QPoint(2, 2)) == (Qt.Edge.LeftEdge | Qt.Edge.TopEdge)
    assert ov._hit_test_edges(QPoint(858, 238)) == (Qt.Edge.RightEdge | Qt.Edge.BottomEdge)
    assert ov._hit_test_edges(QPoint(858, 120)) == Qt.Edge.RightEdge
    assert ov._hit_test_edges(QPoint(430, 238)) == Qt.Edge.BottomEdge
    assert ov._hit_test_edges(QPoint(430, 120)) == Qt.Edge(0)

    # Clear subtitles
    pl.clear_subtitles()
    ov.apply_state(pl.get_state())
    app.processEvents()
    assert len(pl.get_state().subtitles) == 0
    assert not ov.btn_clear.isEnabled()

    ov.close()
    pl.release()
    app.processEvents()


def test_engine_status_and_unload_ram_optimization(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from window_voice_translate.core.types import SttEngineType, TranslationEngineType
    from window_voice_translate.engines.pipeline import TranslationPipeline

    _app = QApplication.instance() or QApplication([])
    sr = SettingsRepository(tmp_path / "config.json")
    mm = ModelManager(tmp_path / "models")
    ts = TranscriptStore()
    pl = TranslationPipeline(sr, mm, ts)

    snap0 = pl.get_runtime_snapshot()
    assert not snap0.stt_is_on
    assert not snap0.tr_is_on
    assert not snap0.any_local_model_loaded
    assert snap0.app_ram_mb > 0.0

    # Simulate SenseVoice + NLLB loaded in memory
    sv = pl.stt_engines[SttEngineType.SENSE_VOICE]
    nllb = pl.translation_engines[TranslationEngineType.NLLB_FAST]
    sv._recognizer = object()  # type: ignore[attr-defined]
    nllb._translator = object()  # type: ignore[attr-defined]
    nllb._loaded_key = ("dummy", "cpu")  # type: ignore[attr-defined]

    snap_on = pl.get_runtime_snapshot()
    assert snap_on.stt_is_on
    assert snap_on.stt_device == "CPU"
    assert snap_on.tr_is_on
    assert snap_on.tr_device == "CPU"
    assert snap_on.any_local_model_loaded

    # Switching STT engine auto-unloads SenseVoice
    sr.update(stt_engine=SttEngineType.WHISPER_TURBO)
    assert not sv.is_loaded
    assert nllb.is_loaded

    # Explicit unload_all_models releases remaining NLLB
    pl.unload_all_models()
    assert not nllb.is_loaded
    snap_off = pl.get_runtime_snapshot()
    assert not snap_off.any_local_model_loaded
    assert not snap_off.stt_is_on
    assert not snap_off.tr_is_on

    pl.release()


def test_fetch_api_models_repeated_no_crash(tmp_path: Path, monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import window_voice_translate.ui.dashboard as dash_mod

    app = QApplication.instance() or QApplication([])
    sr = SettingsRepository(tmp_path / "config.json")
    mm = ModelManager(tmp_path / "models")
    ts = TranscriptStore()
    dash = dash_mod.DashboardWindow(sr, mm, ts)

    calls = 0

    def fake_fetch(base_url: str, api_key: str = "", timeout: float = 4.0) -> list[str]:
        nonlocal calls
        calls += 1
        time.sleep(0.02)
        if calls == 2:
            raise ConnectionError("LM Studio offline")
        return ["qwen2.5-3b-instruct-q4_k_m"]

    monkeypatch.setattr(dash_mod, "fetch_api_models", fake_fetch)

    for attempt in range(3):
        dash._on_fetch_api_models()
        deadline = time.monotonic() + 4.0
        while dash._api_thread is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert dash._api_thread is None
        if attempt == 1:
            assert "Cannot connect" in dash.llm_api_status_lbl.text()
        else:
            assert "1 model(s) ready" in dash.llm_api_status_lbl.text()

    dash.close()
    app.processEvents()


def test_overlay_history_clear_and_resize_edges(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtWidgets import QApplication
    from window_voice_translate.core.types import SubtitleItem
    from window_voice_translate.engines.pipeline import TranslationPipeline
    from window_voice_translate.ui.overlay import OverlayWindow

    app = QApplication.instance() or QApplication([])
    sr = SettingsRepository(tmp_path / "config.json")
    mm = ModelManager(tmp_path / "models")
    ts = TranscriptStore()
    pl = TranslationPipeline(sr, mm, ts)

    for i in range(1, 6):
        pl._upsert_subtitle(
            SubtitleItem(i, f"한국어 문장 {i}", f"hangugeo munjang {i}", f"Translated line {i}", 120, 45),
            2,
            120,
            45,
            None,
        )
    assert len(pl.get_state().subtitles) == 5

    ov = OverlayWindow(sr.get())
    ov.resize(860, 240)
    ov.apply_state(pl.get_state())
    app.processEvents()
    assert ov.btn_clear.isEnabled()

    # Check 8-direction resize hit testing
    assert ov._hit_test_edges(QPoint(2, 2)) == (Qt.Edge.LeftEdge | Qt.Edge.TopEdge)
    assert ov._hit_test_edges(QPoint(858, 238)) == (Qt.Edge.RightEdge | Qt.Edge.BottomEdge)
    assert ov._hit_test_edges(QPoint(858, 120)) == Qt.Edge.RightEdge
    assert ov._hit_test_edges(QPoint(430, 238)) == Qt.Edge.BottomEdge
    assert ov._hit_test_edges(QPoint(430, 120)) == Qt.Edge(0)

    # Clear subtitles
    pl.clear_subtitles()
    ov.apply_state(pl.get_state())
    app.processEvents()
    assert len(pl.get_state().subtitles) == 0
    assert not ov.btn_clear.isEnabled()

    ov.close()
    pl.release()
    app.processEvents()


def test_engine_status_and_unload_ram_optimization(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from window_voice_translate.core.types import SttEngineType, TranslationEngineType
    from window_voice_translate.engines.pipeline import TranslationPipeline

    _app = QApplication.instance() or QApplication([])
    sr = SettingsRepository(tmp_path / "config.json")
    mm = ModelManager(tmp_path / "models")
    ts = TranscriptStore()
    pl = TranslationPipeline(sr, mm, ts)

    snap0 = pl.get_runtime_snapshot()
    assert not snap0.stt_is_on
    assert not snap0.tr_is_on
    assert not snap0.any_local_model_loaded
    assert snap0.app_ram_mb > 0.0

    # Simulate SenseVoice + NLLB loaded in memory
    sv = pl.stt_engines[SttEngineType.SENSE_VOICE]
    nllb = pl.translation_engines[TranslationEngineType.NLLB_FAST]
    sv._recognizer = object()  # type: ignore[attr-defined]
    nllb._translator = object()  # type: ignore[attr-defined]
    nllb._loaded_key = ("dummy", "cpu")  # type: ignore[attr-defined]

    snap_on = pl.get_runtime_snapshot()
    assert snap_on.stt_is_on
    assert snap_on.stt_device == "CPU"
    assert snap_on.tr_is_on
    assert snap_on.tr_device == "CPU"
    assert snap_on.any_local_model_loaded

    # Switching STT engine auto-unloads SenseVoice
    sr.update(stt_engine=SttEngineType.WHISPER_TURBO)
    assert not sv.is_loaded
    assert nllb.is_loaded

    # Explicit unload_all_models releases remaining NLLB
    pl.unload_all_models()
    assert not nllb.is_loaded
    snap_off = pl.get_runtime_snapshot()
    assert not snap_off.any_local_model_loaded
    assert not snap_off.stt_is_on
    assert not snap_off.tr_is_on

    pl.release()
