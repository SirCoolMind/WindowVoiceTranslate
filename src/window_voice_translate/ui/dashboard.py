"""Main 4-tab Dashboard window: Control, Models, Test Lab, History."""

from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from window_voice_translate import MODELS_DIR
from window_voice_translate.audio.capture import (
    list_input_devices,
    list_output_devices,
    list_running_apps,
)
from window_voice_translate.benchmark.runner import (
    DEFAULT_CLIPS,
    BenchmarkRunner,
    EngineBenchmarkSummary,
)
from window_voice_translate.core.cuda_env import is_cuda_available
from window_voice_translate.core.settings import SettingsRepository
from window_voice_translate.core.transcript_store import TranscriptStore
from window_voice_translate.core.types import (
    AppSettings,
    AudioSourceMode,
    ComputeMode,
    LlmBackend,
    PipelineState,
    RuntimeResourceSnapshot,
    SttEngineType,
    SupportedLanguage,
    TranscriptEntry,
    TranslationEngineType,
)
from window_voice_translate.engines.tr_llm import fetch_api_models, normalize_openai_base_url
from window_voice_translate.models.catalog import (
    ALL_MODELS,
    LLM_GEMMA3_4B_ID,
    LLM_QWEN25_3B_ID,
    ModelKind,
)
from window_voice_translate.models.manager import DownloadCancelled, ModelManager
from window_voice_translate.ui.styles import TOKENS, enable_dark_title_bar

_LABEL_WIDTH = 165


def _make_badge(text: str, fg: str, bg: str, border: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color: {fg}; background-color: {bg}; border: 1px solid {border}; "
        "border-radius: 6px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
    )
    return lbl


def _make_field_row(label_text: str, widget_or_layout: QWidget | QHBoxLayout) -> QWidget:
    row = QWidget()
    row.setStyleSheet("background: transparent;")
    hl = QHBoxLayout(row)
    hl.setContentsMargins(0, 0, 0, 0)
    hl.setSpacing(12)

    lbl = QLabel(label_text)
    lbl.setObjectName("FieldLabel")
    lbl.setFixedWidth(_LABEL_WIDTH)
    lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    hl.addWidget(lbl)

    if isinstance(widget_or_layout, QWidget):
        hl.addWidget(widget_or_layout, stretch=1)
    else:
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        wrap.setLayout(widget_or_layout)
        hl.addWidget(wrap, stretch=1)
    return row


class SectionCard(QFrame):
    """Dark surface card with crisp header, optional subtitle, and 1px divider."""

    def __init__(self, title: str, subtitle: str = "") -> None:
        super().__init__()
        self.setObjectName("Card")
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(18, 14, 18, 16)
        self._outer.setSpacing(10)

        head = QVBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(2)
        t_lbl = QLabel(title)
        t_lbl.setObjectName("SectionTitle")
        head.addWidget(t_lbl)
        if subtitle:
            s_lbl = QLabel(subtitle)
            s_lbl.setObjectName("SectionSub")
            s_lbl.setWordWrap(True)
            head.addWidget(s_lbl)
        self._outer.addLayout(head)

        divider = QFrame()
        divider.setObjectName("CardDivider")
        self._outer.addWidget(divider)

        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 2, 0, 0)
        self.body.setSpacing(10)
        self._outer.addLayout(self.body)


class DashboardWindow(QMainWindow):
    start_overlay_requested = Signal()
    stop_overlay_requested = Signal()
    toggle_pause_requested = Signal()
    unload_models_requested = Signal()

    _dl_progress_sig = Signal(str, object, object, str)
    _dl_finished_sig = Signal(str, bool, str)
    _bench_progress_sig = Signal(str)
    _bench_finished_sig = Signal(object, str)
    _api_models_done_sig = Signal(object, str, str)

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
        self._syncing_ui = False
        self._closing = False
        self._download_tasks: dict[str, tuple[threading.Thread, threading.Event]] = {}
        self._bench_thread: threading.Thread | None = None
        self._api_thread: threading.Thread | None = None
        self._model_rows: dict[str, dict[str, object]] = {}

        self.setWindowTitle("WindowVoiceTranslate")
        self.resize(1040, 780)
        self.setMinimumSize(820, 620)
        enable_dark_title_bar(self)

        central = QWidget()
        central.setObjectName("DashboardRoot")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 14, 16, 16)
        outer.setSpacing(10)

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)

        self._build_control_tab()
        self._build_models_tab()
        self._build_test_lab_tab()
        self._build_history_tab()

        self._dl_progress_sig.connect(
            self._on_download_progress, Qt.ConnectionType.QueuedConnection
        )
        self._dl_finished_sig.connect(
            self._on_download_finished, Qt.ConnectionType.QueuedConnection
        )
        self._bench_progress_sig.connect(
            self.bench_progress_lbl.setText, Qt.ConnectionType.QueuedConnection
        )
        self._bench_finished_sig.connect(
            self._on_benchmark_finished, Qt.ConnectionType.QueuedConnection
        )
        self._api_models_done_sig.connect(
            self._on_fetch_api_models_done, Qt.ConnectionType.QueuedConnection
        )

        self.sync_from_settings(settings_repo.get())
        self.refresh_models_tab()
        self.refresh_history()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        enable_dark_title_bar(self)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.cancel_all_background_tasks()
        super().closeEvent(event)

    def cancel_all_background_tasks(self) -> None:
        self._closing = True
        for _mid, (thread, cancel_ev) in list(self._download_tasks.items()):
            cancel_ev.set()
            if thread.is_alive():
                thread.join(timeout=2.0)
        if self._bench_thread is not None and self._bench_thread.is_alive():
            self._bench_thread.join(timeout=2.0)
        if self._api_thread is not None and self._api_thread.is_alive():
            self._api_thread.join(timeout=2.0)

    # ------------------------------------------------------------------ Control Tab
    def _build_control_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName("ScrollPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 20)
        layout.setSpacing(14)

        # Top compact hardware + hotkeys strip
        top_strip = QHBoxLayout()
        top_strip.setSpacing(8)
        cuda_ok, cuda_msg = is_cuda_available()
        if cuda_ok:
            hw_badge = _make_badge(
                f"GPU: {cuda_msg}",
                TOKENS["success_fg"],
                TOKENS["success_bg"],
                TOKENS["success_border"],
            )
        else:
            hw_badge = _make_badge(
                f"Compute: {cuda_msg}",
                TOKENS["warning_fg"],
                TOKENS["warning_bg"],
                TOKENS["warning_border"],
            )
        top_strip.addWidget(hw_badge)
        top_strip.addStretch(1)

        for hk in ("Ctrl+Alt+P Pause", "Ctrl+Alt+H Overlay", "Ctrl+Alt+L Lock"):
            top_strip.addWidget(
                _make_badge(hk, TOKENS["text_secondary"], TOKENS["bg_surface"], TOKENS["border_subtle"])
            )
        layout.addLayout(top_strip)

        # Hero: Live Subtitle Overlay card
        hero = SectionCard(
            "Live Subtitle Overlay",
            "Captures system or per-app audio via WASAPI and renders always-on-top Hangul, Romanization, and Translation.",
        )
        hb = QHBoxLayout()
        hb.setSpacing(10)
        self.btn_start_stop = QPushButton("Start Floating Overlay")
        self.btn_start_stop.setObjectName("PrimaryBtn")
        self.btn_start_stop.setMinimumHeight(38)
        self.btn_start_stop.setMinimumWidth(190)
        self.btn_start_stop.clicked.connect(self._on_start_stop_clicked)
        hb.addWidget(self.btn_start_stop)

        self.btn_pause_dash = QPushButton("Pause")
        self.btn_pause_dash.setMinimumHeight(38)
        self.btn_pause_dash.setEnabled(False)
        self.btn_pause_dash.clicked.connect(self.toggle_pause_requested.emit)
        hb.addWidget(self.btn_pause_dash)

        self.live_status_dot = QLabel("●")
        self.live_status_dot.setStyleSheet(f"color: {TOKENS['text_muted']}; font-size: 13px; padding-left: 8px;")
        hb.addWidget(self.live_status_dot)

        self.live_status_lbl = QLabel("Idle — click Start Floating Overlay to begin")
        self.live_status_lbl.setStyleSheet(f"color: {TOKENS['text_secondary']}; font-weight: 500;")
        self.live_status_lbl.setWordWrap(True)
        hb.addWidget(self.live_status_lbl, stretch=1)
        hero.body.addLayout(hb)

        # Runtime Engine ON/OFF & RAM/CPU optimization strip
        res_row = QHBoxLayout()
        res_row.setContentsMargins(0, 4, 0, 0)
        res_row.setSpacing(8)

        self.stt_status_pill = _make_badge(
            "STT: OFF", TOKENS["text_muted"], TOKENS["bg_input"], TOKENS["border_subtle"]
        )
        res_row.addWidget(self.stt_status_pill)

        self.tr_status_pill = _make_badge(
            "TR: OFF", TOKENS["text_muted"], TOKENS["bg_input"], TOKENS["border_subtle"]
        )
        res_row.addWidget(self.tr_status_pill)

        self.resource_pill = _make_badge(
            "RAM 0 MB · CPU 0.0%", TOKENS["text_secondary"], TOKENS["bg_input"], TOKENS["border_subtle"]
        )
        self.resource_pill.setStyleSheet(
            f"color: {TOKENS['text_secondary']}; background-color: {TOKENS['bg_input']}; "
            f"border: 1px solid {TOKENS['border_subtle']}; border-radius: 6px; padding: 3px 9px; "
            "font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 11px; font-weight: 600;"
        )
        res_row.addWidget(self.resource_pill)

        res_row.addStretch(1)

        self.btn_unload_models = QPushButton("Unload Models")
        self.btn_unload_models.setObjectName("GhostBtn")
        self.btn_unload_models.setEnabled(False)
        self.btn_unload_models.setToolTip("Free loaded STT & Translation models from RAM/VRAM")
        self.btn_unload_models.clicked.connect(self.unload_models_requested.emit)
        res_row.addWidget(self.btn_unload_models)

        hero.body.addLayout(res_row)
        layout.addWidget(hero)

        # Audio Capture Card (conditional source rows)
        audio_card = SectionCard(
            "Audio Capture",
            "Choose system output, an isolated Windows 11 app, or your microphone.",
        )
        self.cmb_audio_source = QComboBox()
        for m in AudioSourceMode:
            self.cmb_audio_source.addItem(m.display_name, m)
        self.cmb_audio_source.currentIndexChanged.connect(self._on_audio_source_changed)
        audio_card.body.addWidget(_make_field_row("Source Mode", self.cmb_audio_source))

        out_hl = QHBoxLayout()
        out_hl.setContentsMargins(0, 0, 0, 0)
        out_hl.setSpacing(8)
        self.cmb_output_dev = QComboBox()
        self.cmb_output_dev.currentIndexChanged.connect(self._on_output_dev_changed)
        out_hl.addWidget(self.cmb_output_dev, stretch=1)
        btn_ref_out = QPushButton("Refresh")
        btn_ref_out.clicked.connect(self._populate_audio_lists)
        out_hl.addWidget(btn_ref_out)
        self.row_output_dev = _make_field_row("System Output Device", out_hl)
        audio_card.body.addWidget(self.row_output_dev)

        app_hl = QHBoxLayout()
        app_hl.setContentsMargins(0, 0, 0, 0)
        app_hl.setSpacing(8)
        self.cmb_app_pid = QComboBox()
        self.cmb_app_pid.currentIndexChanged.connect(self._on_app_pid_changed)
        app_hl.addWidget(self.cmb_app_pid, stretch=1)
        btn_ref_app = QPushButton("Refresh Apps")
        btn_ref_app.clicked.connect(self._populate_app_list)
        app_hl.addWidget(btn_ref_app)
        self.row_app_pid = _make_field_row("Target App", app_hl)
        audio_card.body.addWidget(self.row_app_pid)

        in_hl = QHBoxLayout()
        in_hl.setContentsMargins(0, 0, 0, 0)
        in_hl.setSpacing(8)
        self.cmb_input_dev = QComboBox()
        self.cmb_input_dev.currentIndexChanged.connect(self._on_input_dev_changed)
        in_hl.addWidget(self.cmb_input_dev, stretch=1)
        btn_ref_in = QPushButton("Refresh")
        btn_ref_in.clicked.connect(self._populate_audio_lists)
        in_hl.addWidget(btn_ref_in)
        self.row_input_dev = _make_field_row("Microphone Device", in_hl)
        audio_card.body.addWidget(self.row_input_dev)
        layout.addWidget(audio_card)

        # Engines Card
        eng_card = SectionCard(
            "Speech-to-Text & Translation",
            "Swap STT and translation engines anytime; compare speed vs slang accuracy in Test Lab.",
        )
        lang_hl = QHBoxLayout()
        lang_hl.setContentsMargins(0, 0, 0, 0)
        lang_hl.setSpacing(10)
        self.cmb_src_lang = QComboBox()
        for lang in SupportedLanguage.source_languages():
            self.cmb_src_lang.addItem(lang.display_name, lang)
        self.cmb_src_lang.currentIndexChanged.connect(
            lambda: self._update_setting(source_language=self.cmb_src_lang.currentData())
        )
        self.cmb_tgt_lang = QComboBox()
        for lang in SupportedLanguage.target_languages():
            self.cmb_tgt_lang.addItem(lang.display_name, lang)
        self.cmb_tgt_lang.currentIndexChanged.connect(
            lambda: self._update_setting(target_language=self.cmb_tgt_lang.currentData())
        )
        lang_hl.addWidget(self.cmb_src_lang, stretch=1)
        arrow_lbl = QLabel("→")
        arrow_lbl.setStyleSheet(f"color: {TOKENS['text_muted']}; font-weight: 700; padding: 0 4px;")
        lang_hl.addWidget(arrow_lbl)
        lang_hl.addWidget(self.cmb_tgt_lang, stretch=1)
        eng_card.body.addWidget(_make_field_row("Language Pair", lang_hl))

        self.cmb_stt = QComboBox()
        for stt in SttEngineType:
            self.cmb_stt.addItem(stt.display_name, stt)
        self.cmb_stt.currentIndexChanged.connect(
            lambda: self._update_setting(stt_engine=self.cmb_stt.currentData())
        )
        eng_card.body.addWidget(_make_field_row("STT Engine", self.cmb_stt))

        self.cmb_tr = QComboBox()
        for tr in TranslationEngineType:
            self.cmb_tr.addItem(tr.display_name, tr)
        self.cmb_tr.currentIndexChanged.connect(
            lambda: self._update_setting(translation_engine=self.cmb_tr.currentData())
        )
        eng_card.body.addWidget(_make_field_row("Translator", self.cmb_tr))

        self.cmb_compute = QComboBox()
        for comp in ComputeMode:
            self.cmb_compute.addItem(comp.display_name, comp)
        self.cmb_compute.currentIndexChanged.connect(
            lambda: self._update_setting(compute_mode=self.cmb_compute.currentData())
        )
        eng_card.body.addWidget(_make_field_row("Compute Mode", self.cmb_compute))
        layout.addWidget(eng_card)

        # Local LLM Card (Managed llama-server, LM Studio, Ollama, Custom API)
        llm_card = SectionCard(
            "Local LLM Translation",
            "Natural casual Korean, idol banter, and uncensored slang via built-in GGUF, LM Studio, Ollama, or OpenAI API.",
        )
        self.cmb_llm_backend = QComboBox()
        for backend in LlmBackend:
            self.cmb_llm_backend.addItem(backend.display_name, backend)
        self.cmb_llm_backend.currentIndexChanged.connect(self._on_llm_backend_changed)
        llm_card.body.addWidget(_make_field_row("LLM Backend", self.cmb_llm_backend))

        self.cmb_llm_model = QComboBox()
        self.cmb_llm_model.addItem("Qwen2.5-3B-Instruct (Q4_K_M)", LLM_QWEN25_3B_ID)
        self.cmb_llm_model.addItem("Gemma-3-4B-it (Q4_K_M)", LLM_GEMMA3_4B_ID)
        self.cmb_llm_model.currentIndexChanged.connect(
            lambda: self._update_setting(llm_model_id=self.cmb_llm_model.currentData(), llm_custom_gguf_path="")
        )
        self.row_llm_gguf = _make_field_row("GGUF Model", self.cmb_llm_model)
        llm_card.body.addWidget(self.row_llm_gguf)

        self.txt_api_url = QLineEdit()
        self.txt_api_url.setPlaceholderText("http://localhost:1234/v1")
        self.txt_api_url.editingFinished.connect(
            lambda: self._update_setting(llm_api_base_url=self.txt_api_url.text().strip())
        )
        self.row_api_url = _make_field_row("API Base URL", self.txt_api_url)
        llm_card.body.addWidget(self.row_api_url)

        api_model_hl = QHBoxLayout()
        api_model_hl.setContentsMargins(0, 0, 0, 0)
        api_model_hl.setSpacing(8)
        self.cmb_api_model = QComboBox()
        self.cmb_api_model.setEditable(True)
        self.cmb_api_model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        if self.cmb_api_model.lineEdit() is not None:
            self.cmb_api_model.lineEdit().setPlaceholderText("Auto-detect loaded model")
            self.cmb_api_model.lineEdit().editingFinished.connect(self._on_api_model_edited)
        self.cmb_api_model.activated.connect(lambda _idx: self._on_api_model_edited())
        api_model_hl.addWidget(self.cmb_api_model, stretch=1)

        self.btn_fetch_api_models = QPushButton("Fetch Models / Test")
        self.btn_fetch_api_models.clicked.connect(self._on_fetch_api_models)
        api_model_hl.addWidget(self.btn_fetch_api_models)
        self.row_api_model = _make_field_row("API Model", api_model_hl)
        llm_card.body.addWidget(self.row_api_model)

        self.txt_api_key = QLineEdit()
        self.txt_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_api_key.setPlaceholderText("Optional Bearer API key")
        self.txt_api_key.editingFinished.connect(
            lambda: self._update_setting(llm_api_key=self.txt_api_key.text().strip())
        )
        self.row_api_key = _make_field_row("API Key (Optional)", self.txt_api_key)
        llm_card.body.addWidget(self.row_api_key)

        self.llm_api_status_lbl = QLabel("")
        self.llm_api_status_lbl.setWordWrap(True)
        self.llm_api_status_lbl.setStyleSheet(f"color: {TOKENS['text_muted']}; font-size: 12px;")
        self.llm_api_status_lbl.hide()
        llm_card.body.addWidget(self.llm_api_status_lbl)

        self.chk_uncensored = QCheckBox(
            "Uncensored casual Korean slang && swearing prompt (씨발, 개빡치네)"
        )
        self.chk_uncensored.toggled.connect(
            lambda v: self._update_setting(llm_uncensored_slang=v)
        )
        llm_card.body.addWidget(self.chk_uncensored)
        layout.addWidget(llm_card)

        # Silero VAD & Overlay Display Card
        tune_card = SectionCard(
            "Silero VAD & Overlay Display",
            "Tune pause chunking for fast Korean speakers and customize visible subtitle lines.",
        )
        vad_hl = QHBoxLayout()
        vad_hl.setContentsMargins(0, 0, 0, 0)
        vad_hl.setSpacing(10)
        self.spin_vad_silence = QDoubleSpinBox()
        self.spin_vad_silence.setRange(0.20, 2.00)
        self.spin_vad_silence.setSingleStep(0.05)
        self.spin_vad_silence.setSuffix(" s")
        self.spin_vad_silence.valueChanged.connect(
            lambda v: self._update_setting(vad_min_silence_sec=v)
        )
        self.spin_vad_max = QDoubleSpinBox()
        self.spin_vad_max.setRange(2.0, 15.0)
        self.spin_vad_max.setSingleStep(0.5)
        self.spin_vad_max.setSuffix(" s")
        self.spin_vad_max.valueChanged.connect(
            lambda v: self._update_setting(vad_max_chunk_sec=v)
        )
        lbl_sil = QLabel("Min Silence")
        lbl_sil.setObjectName("MutedLabel")
        lbl_max = QLabel("Max Chunk")
        lbl_max.setObjectName("MutedLabel")
        vad_hl.addWidget(lbl_sil)
        vad_hl.addWidget(self.spin_vad_silence)
        vad_hl.addSpacing(8)
        vad_hl.addWidget(lbl_max)
        vad_hl.addWidget(self.spin_vad_max)
        vad_hl.addStretch(1)
        tune_card.body.addWidget(_make_field_row("VAD Timing", vad_hl))

        ov_hl = QHBoxLayout()
        ov_hl.setContentsMargins(0, 0, 0, 0)
        ov_hl.setSpacing(10)
        self.spin_utterances = QSpinBox()
        self.spin_utterances.setRange(1, 3)
        self.spin_utterances.valueChanged.connect(
            lambda v: self._update_setting(overlay_max_utterances=v)
        )
        self.spin_font = QSpinBox()
        self.spin_font.setRange(12, 36)
        self.spin_font.setSuffix(" px")
        self.spin_font.valueChanged.connect(
            lambda v: self._update_setting(overlay_font_size=v)
        )
        self.spin_opacity = QDoubleSpinBox()
        self.spin_opacity.setRange(0.25, 0.98)
        self.spin_opacity.setSingleStep(0.05)
        self.spin_opacity.valueChanged.connect(
            lambda v: self._update_setting(overlay_opacity=v)
        )
        for cap, spin in (
            ("Utterances", self.spin_utterances),
            ("Font", self.spin_font),
            ("Opacity", self.spin_opacity),
        ):
            cap_lbl = QLabel(cap)
            cap_lbl.setObjectName("MutedLabel")
            ov_hl.addWidget(cap_lbl)
            ov_hl.addWidget(spin)
            ov_hl.addSpacing(6)
        ov_hl.addStretch(1)
        tune_card.body.addWidget(_make_field_row("Overlay Style", ov_hl))

        chk_hl = QHBoxLayout()
        chk_hl.setContentsMargins(0, 0, 0, 0)
        chk_hl.setSpacing(18)
        self.chk_orig = QCheckBox("Original Hangul")
        self.chk_orig.toggled.connect(lambda v: self._update_setting(show_original=v))
        self.chk_rom = QCheckBox("Romanization (Liaison)")
        self.chk_rom.toggled.connect(lambda v: self._update_setting(show_romanization=v))
        self.chk_lat = QCheckBox("Latency Badge")
        self.chk_lat.toggled.connect(lambda v: self._update_setting(show_latency_badge=v))
        chk_hl.addWidget(self.chk_orig)
        chk_hl.addWidget(self.chk_rom)
        chk_hl.addWidget(self.chk_lat)
        chk_hl.addStretch(1)
        tune_card.body.addWidget(_make_field_row("Visible Lines", chk_hl))
        layout.addWidget(tune_card)

        layout.addStretch(1)
        scroll.setWidget(page)
        self.tabs.addTab(scroll, "Control")

        self._populate_audio_lists()
        self._populate_app_list()

    def _update_conditional_rows(self, s: AppSettings) -> None:
        self.row_output_dev.setVisible(s.audio_source == AudioSourceMode.SYSTEM_LOOPBACK)
        self.row_app_pid.setVisible(s.audio_source == AudioSourceMode.APP_LOOPBACK)
        self.row_input_dev.setVisible(s.audio_source == AudioSourceMode.MICROPHONE)
        is_managed = s.llm_backend == LlmBackend.MANAGED_LLAMA
        self.row_llm_gguf.setVisible(is_managed)
        self.row_api_url.setVisible(not is_managed)
        self.row_api_model.setVisible(not is_managed)
        self.row_api_key.setVisible(s.llm_backend == LlmBackend.CUSTOM_API)
        if is_managed:
            self.llm_api_status_lbl.hide()

    def _populate_audio_lists(self) -> None:
        self._syncing_ui = True
        try:
            cur_out = self.settings_repo.get().output_device_index
            self.cmb_output_dev.clear()
            self.cmb_output_dev.addItem("Default Windows Output (Loopback)", None)
            for dev in list_output_devices():
                label = f"{dev.name} ({dev.sample_rate} Hz)"
                if dev.is_default:
                    label = f"[Default] {label}"
                self.cmb_output_dev.addItem(label, dev.index)
            idx_out = self.cmb_output_dev.findData(cur_out)
            if idx_out >= 0:
                self.cmb_output_dev.setCurrentIndex(idx_out)

            cur_in = self.settings_repo.get().input_device_index
            self.cmb_input_dev.clear()
            self.cmb_input_dev.addItem("Default Microphone", None)
            for dev in list_input_devices():
                label = f"{dev.name} ({dev.sample_rate} Hz)"
                if dev.is_default:
                    label = f"[Default] {label}"
                self.cmb_input_dev.addItem(label, dev.index)
            idx_in = self.cmb_input_dev.findData(cur_in)
            if idx_in >= 0:
                self.cmb_input_dev.setCurrentIndex(idx_in)
        finally:
            self._syncing_ui = False

    def _populate_app_list(self) -> None:
        self._syncing_ui = True
        try:
            cur_pid = self.settings_repo.get().target_app_pid
            self.cmb_app_pid.clear()
            self.cmb_app_pid.addItem("-- Select a running app --", None)
            for app in list_running_apps():
                self.cmb_app_pid.addItem(app.display_label, app.pid)
            idx = self.cmb_app_pid.findData(cur_pid)
            if idx >= 0:
                self.cmb_app_pid.setCurrentIndex(idx)
        finally:
            self._syncing_ui = False

    # ------------------------------------------------------------------ Models Tab
    def _build_models_tab(self) -> None:
        page = QWidget()
        page.setObjectName("ScrollPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(10)
        self.models_summary_lbl = QLabel(f"Models stored in {MODELS_DIR}")
        self.models_summary_lbl.setObjectName("MutedLabel")
        top.addWidget(self.models_summary_lbl, stretch=1)

        btn_import = QPushButton("Import Local .gguf")
        btn_import.clicked.connect(self._on_import_gguf)
        top.addWidget(btn_import)

        btn_open_dir = QPushButton("Open Models Folder")
        btn_open_dir.clicked.connect(lambda: os.startfile(str(MODELS_DIR)))
        top.addWidget(btn_open_dir)
        layout.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        container.setObjectName("ScrollPage")
        self.models_list_layout = QVBoxLayout(container)
        self.models_list_layout.setContentsMargins(0, 0, 6, 8)
        self.models_list_layout.setSpacing(10)

        kind_labels = {
            ModelKind.VAD: "VAD",
            ModelKind.SENSE_VOICE: "STT",
            ModelKind.ZIPFORMER_KO: "STT",
            ModelKind.WHISPER: "STT",
            ModelKind.NLLB: "Translator",
            ModelKind.LLAMA_SERVER: "Runtime",
            ModelKind.LLM_GGUF: "Local LLM",
        }

        for spec in ALL_MODELS:
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(16, 14, 16, 14)
            cl.setSpacing(8)

            head = QHBoxLayout()
            head.setSpacing(8)
            title = QLabel(spec.name)
            title.setObjectName("SectionTitle")
            head.addWidget(title)
            head.addWidget(
                _make_badge(
                    kind_labels.get(spec.kind, "Model"),
                    "#93C5FD",
                    "#17253D",
                    "#28416B",
                )
            )
            head.addWidget(
                _make_badge(
                    spec.size_label,
                    TOKENS["text_secondary"],
                    TOKENS["bg_input"],
                    TOKENS["border_subtle"],
                )
            )
            head.addStretch(1)
            cl.addLayout(head)

            desc = QLabel(spec.description)
            desc.setWordWrap(True)
            desc.setStyleSheet(f"color: {TOKENS['text_secondary']};")
            cl.addWidget(desc)

            row = QHBoxLayout()
            row.setSpacing(10)
            status_lbl = QLabel("Checking...")
            status_lbl.setMinimumWidth(190)
            row.addWidget(status_lbl)

            pbar = QProgressBar()
            pbar.setVisible(False)
            row.addWidget(pbar, stretch=1)

            row.addStretch(1)

            btn_dl = QPushButton("Download")
            btn_dl.setObjectName("PrimaryBtn")
            btn_dl.clicked.connect(lambda _=False, mid=spec.id: self._start_download(mid))
            row.addWidget(btn_dl)

            btn_cancel = QPushButton("Cancel")
            btn_cancel.setVisible(False)
            btn_cancel.clicked.connect(lambda _=False, mid=spec.id: self._cancel_download(mid))
            row.addWidget(btn_cancel)

            btn_del = QPushButton("Delete")
            btn_del.setObjectName("DangerBtn")
            btn_del.clicked.connect(lambda _=False, mid=spec.id: self._delete_model(mid))
            row.addWidget(btn_del)

            cl.addLayout(row)
            self.models_list_layout.addWidget(card)
            self._model_rows[spec.id] = {
                "status": status_lbl,
                "pbar": pbar,
                "btn_dl": btn_dl,
                "btn_cancel": btn_cancel,
                "btn_del": btn_del,
            }

        self.models_list_layout.addStretch(1)
        scroll.setWidget(container)
        layout.addWidget(scroll)
        self.tabs.addTab(page, "Models")

    def refresh_models_tab(self) -> None:
        statuses_list = self.model_manager.get_all_statuses()
        statuses = {s.spec.id: s for s in statuses_list}
        ready_count = sum(1 for s in statuses_list if s.is_ready)
        total_mb = sum(s.disk_bytes for s in statuses_list) / (1024 * 1024)
        self.models_summary_lbl.setText(
            f"{ready_count} of {len(statuses_list)} models ready ({total_mb:.1f} MB)  •  Folder: {MODELS_DIR}"
        )

        for mid, widgets in self._model_rows.items():
            st = statuses.get(mid)
            if not st:
                continue
            downloading = mid in self._download_tasks
            status_lbl: QLabel = widgets["status"]  # type: ignore[assignment]
            btn_dl: QPushButton = widgets["btn_dl"]  # type: ignore[assignment]
            btn_del: QPushButton = widgets["btn_del"]  # type: ignore[assignment]
            btn_cancel: QPushButton = widgets["btn_cancel"]  # type: ignore[assignment]
            pbar: QProgressBar = widgets["pbar"]  # type: ignore[assignment]

            if downloading:
                btn_dl.setVisible(False)
                btn_del.setVisible(False)
                btn_cancel.setVisible(True)
                pbar.setVisible(True)
            else:
                btn_cancel.setVisible(False)
                pbar.setVisible(False)
                if st.is_ready:
                    mb = st.disk_bytes / (1024 * 1024)
                    status_lbl.setText(f"● Ready ({mb:.1f} MB)")
                    status_lbl.setStyleSheet(f"color: {TOKENS['success_fg']}; font-weight: 600;")
                    btn_dl.setVisible(False)
                    btn_del.setVisible(True)
                else:
                    status_lbl.setText("○ Not downloaded")
                    status_lbl.setStyleSheet(f"color: {TOKENS['text_muted']};")
                    btn_dl.setVisible(True)
                    btn_del.setVisible(False)

    def _start_download(self, model_id: str) -> None:
        if model_id in self._download_tasks:
            return
        cancel_ev = threading.Event()

        def run_dl() -> None:
            try:
                self.model_manager.download_model(
                    model_id,
                    progress_cb=lambda d, t, m: (
                        self._dl_progress_sig.emit(model_id, d, t, m)
                        if not self._closing
                        else None
                    ),
                    cancel_event=cancel_ev,
                )
                if not self._closing:
                    self._dl_finished_sig.emit(model_id, True, "Ready")
            except DownloadCancelled:
                if not self._closing:
                    self._dl_finished_sig.emit(model_id, False, "Cancelled")
            except Exception as exc:
                if not self._closing:
                    self._dl_finished_sig.emit(model_id, False, str(exc))

        thread = threading.Thread(target=run_dl, daemon=True, name=f"Download-{model_id}")
        self._download_tasks[model_id] = (thread, cancel_ev)

        widgets = self._model_rows.get(model_id)
        if widgets:
            btn_cancel: QPushButton = widgets["btn_cancel"]  # type: ignore[assignment]
            btn_cancel.setEnabled(True)
            btn_cancel.setText("Cancel")
        self.refresh_models_tab()
        thread.start()

    def _cancel_download(self, model_id: str) -> None:
        entry = self._download_tasks.get(model_id)
        if not entry:
            return
        entry[1].set()
        widgets = self._model_rows.get(model_id)
        if widgets:
            btn_cancel: QPushButton = widgets["btn_cancel"]  # type: ignore[assignment]
            status_lbl: QLabel = widgets["status"]  # type: ignore[assignment]
            btn_cancel.setEnabled(False)
            btn_cancel.setText("Cancelling...")
            status_lbl.setText("Cancelling...")
            status_lbl.setStyleSheet(f"color: {TOKENS['warning_fg']}; font-weight: 500;")

    def _on_download_progress(self, model_id: str, done: object, total: object, msg: str) -> None:
        widgets = self._model_rows.get(model_id)
        if not widgets or model_id not in self._download_tasks:
            return
        done_i = int(done or 0)  # type: ignore[arg-type]
        total_i = int(total or 0)  # type: ignore[arg-type]
        status_lbl: QLabel = widgets["status"]  # type: ignore[assignment]
        pbar: QProgressBar = widgets["pbar"]  # type: ignore[assignment]
        status_lbl.setText(msg)
        status_lbl.setStyleSheet(f"color: {TOKENS['focus_ring']}; font-weight: 500;")
        if total_i > 0:
            pbar.setRange(0, 100)
            pbar.setValue(int(min(100, (done_i * 100) // total_i)))
        else:
            pbar.setRange(0, 0)

    def _on_download_finished(self, model_id: str, ok: bool, msg: str) -> None:
        self._download_tasks.pop(model_id, None)
        self.refresh_models_tab()
        if not ok and msg != "Cancelled":
            QMessageBox.warning(self, "Download Failed", f"{model_id}: {msg}")

    def _delete_model(self, model_id: str) -> None:
        reply = QMessageBox.question(
            self,
            "Delete Model",
            f"Delete local files for '{model_id}'?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.model_manager.delete_model(model_id)
            self.refresh_models_tab()

    def _on_import_gguf(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Local GGUF Model",
            str(Path.home() / "Downloads"),
            "GGUF Models (*.gguf);;All Files (*.*)",
        )
        if not file_path:
            return
        try:
            dest = self.model_manager.import_local_gguf(Path(file_path))
            self.settings_repo.update(llm_custom_gguf_path=str(dest))
            self.refresh_models_tab()
            QMessageBox.information(self, "Imported", f"Copied GGUF to {dest}")
        except Exception as exc:
            QMessageBox.warning(self, "Import Error", str(exc))

    # ------------------------------------------------------------------ Test Lab Tab
    def _build_test_lab_tab(self) -> None:
        page = QWidget()
        page.setObjectName("ScrollPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(10)
        lbl_mode = QLabel("Translation Mode:")
        lbl_mode.setObjectName("FieldLabel")
        top.addWidget(lbl_mode)

        self.cmb_bench_tr = QComboBox()
        self.cmb_bench_tr.addItem("Compare All Ready Translators (NLLB + Whisper->EN + LLM)", "compare_all")
        self.cmb_bench_tr.addItem("NLLB-200 Fast Only", TranslationEngineType.NLLB_FAST.value)
        self.cmb_bench_tr.addItem("Whisper Direct -> EN Only", TranslationEngineType.WHISPER_DIRECT.value)
        self.cmb_bench_tr.addItem("Local LLM Only", TranslationEngineType.LOCAL_LLM.value)
        top.addWidget(self.cmb_bench_tr, stretch=1)

        self.btn_run_bench = QPushButton("Run Benchmark")
        self.btn_run_bench.setObjectName("PrimaryBtn")
        self.btn_run_bench.clicked.connect(self._on_run_benchmark)
        top.addWidget(self.btn_run_bench)
        layout.addLayout(top)

        self.bench_progress_lbl = QLabel(
            f"Test clips: {', '.join(c.title for c in DEFAULT_CLIPS)}"
        )
        self.bench_progress_lbl.setObjectName("MutedLabel")
        layout.addWidget(self.bench_progress_lbl)

        self.bench_summary_lbl = QLabel("")
        self.bench_summary_lbl.setWordWrap(True)
        self.bench_summary_lbl.setStyleSheet(
            f"background-color: {TOKENS['bg_surface']}; border: 1px solid {TOKENS['border_subtle']}; "
            f"border-radius: 10px; padding: 10px 14px; color: {TOKENS['success_fg']}; font-weight: 600;"
        )
        self.bench_summary_lbl.hide()
        layout.addWidget(self.bench_summary_lbl)

        self.bench_empty_lbl = QLabel(
            "Click 'Run Benchmark' to measure Character Accuracy % and latency across all downloaded STT and Translation models."
        )
        self.bench_empty_lbl.setObjectName("EmptyState")
        self.bench_empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bench_empty_lbl.setWordWrap(True)
        layout.addWidget(self.bench_empty_lbl, stretch=1)

        self.bench_table = QTableWidget(0, 6)
        self.bench_table.setHorizontalHeaderLabels(
            ["STT Engine", "Clip", "Acc %", "STT ms", "Hangul + Romanization", "Translations (Latency)"]
        )
        self.bench_table.setAlternatingRowColors(True)
        self.bench_table.setWordWrap(True)
        self.bench_table.verticalHeader().setVisible(False)
        self.bench_table.verticalHeader().setDefaultSectionSize(48)
        self.bench_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        hdr = self.bench_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.bench_table.hide()
        layout.addWidget(self.bench_table, stretch=1)

        self.tabs.addTab(page, "Test Lab")

    def _on_run_benchmark(self) -> None:
        if self._bench_thread is not None:
            return
        self.btn_run_bench.setEnabled(False)
        self.bench_progress_lbl.setText("Starting benchmark...")
        runner = BenchmarkRunner(self.model_manager, self.settings_repo)
        tr_mode = str(self.cmb_bench_tr.currentData())

        def run_bench() -> None:
            try:
                summaries = runner.run(
                    translation_mode=tr_mode,
                    progress_cb=lambda m: self._bench_progress_sig.emit(m) if not self._closing else None,
                )
                if not self._closing:
                    self._bench_finished_sig.emit(summaries, "")
            except Exception as exc:
                if not self._closing:
                    self._bench_finished_sig.emit(None, str(exc))

        thread = threading.Thread(target=run_bench, daemon=True, name="BenchmarkWorker")
        self._bench_thread = thread
        thread.start()

    def _on_benchmark_finished(self, summaries: object, err: str) -> None:
        self.btn_run_bench.setEnabled(True)
        self._bench_thread = None

        if err or not isinstance(summaries, list):
            self.bench_progress_lbl.setText(f"Benchmark error: {err}")
            QMessageBox.warning(self, "Benchmark Error", err or "Unknown error")
            return

        typed: list[EngineBenchmarkSummary] = summaries
        self.populate_benchmark_results(typed)

    def populate_benchmark_results(self, typed: list[EngineBenchmarkSummary]) -> None:
        self.bench_progress_lbl.setText(f"Completed across {len(typed)} downloaded STT engine(s).")
        lines = [
            f"#{i + 1} {s.engine.display_name}: Avg Accuracy {s.average_accuracy_percent:.1f}%  |  Avg STT {s.average_stt_latency_ms} ms"
            for i, s in enumerate(typed)
        ]
        self.bench_summary_lbl.setText("\n".join(lines))
        self.bench_summary_lbl.show()
        self.bench_empty_lbl.hide()
        self.bench_table.show()

        rows = sum(len(s.clip_results) for s in typed)
        self.bench_table.setRowCount(rows)
        r_idx = 0
        for s in typed:
            for cr in s.clip_results:
                self.bench_table.setItem(r_idx, 0, QTableWidgetItem(s.engine.short_name))
                self.bench_table.setItem(r_idx, 1, QTableWidgetItem(f"{cr.clip.title}\n({cr.clip.category})"))
                acc_txt = f"{cr.accuracy_percent:.1f}%" if cr.accuracy_percent is not None else "N/A"
                self.bench_table.setItem(r_idx, 2, QTableWidgetItem(acc_txt))
                self.bench_table.setItem(r_idx, 3, QTableWidgetItem(f"{cr.stt_latency_ms} ms"))

                if cr.error:
                    stt_col = f"ERROR: {cr.error}"
                else:
                    stt_col = f"{cr.recognized_text}\n[{cr.romanized_text}]" if cr.romanized_text else cr.recognized_text
                self.bench_table.setItem(r_idx, 4, QTableWidgetItem(stt_col))

                tr_parts = []
                for t in cr.translations:
                    if t.error:
                        tr_parts.append(f"{t.engine_label} ({t.latency_ms}ms): {t.translated_text} [{t.error}]")
                    else:
                        tr_parts.append(f"{t.engine_label} ({t.latency_ms}ms): {t.translated_text}")
                self.bench_table.setItem(r_idx, 5, QTableWidgetItem("\n".join(tr_parts) or "(No translator downloaded)"))
                r_idx += 1
        self.bench_table.resizeRowsToContents()

    # ------------------------------------------------------------------ History Tab
    def _build_history_tab(self) -> None:
        page = QWidget()
        page.setObjectName("ScrollPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.txt_history_search = QLineEdit()
        self.txt_history_search.setPlaceholderText("Search Hangul, romanization, or translation...")
        self.txt_history_search.textChanged.connect(lambda _: self.refresh_history())
        top.addWidget(self.txt_history_search, stretch=1)

        btn_txt = QPushButton("Export .txt")
        btn_txt.clicked.connect(lambda: self._export_history("txt"))
        top.addWidget(btn_txt)

        btn_srt = QPushButton("Export .srt")
        btn_srt.clicked.connect(lambda: self._export_history("srt"))
        top.addWidget(btn_srt)

        btn_clear = QPushButton("Clear")
        btn_clear.setObjectName("DangerBtn")
        btn_clear.clicked.connect(self._clear_history)
        top.addWidget(btn_clear)
        layout.addLayout(top)

        self.history_empty_lbl = QLabel(
            "No live transcripts yet. Start the Floating Overlay and play Korean speech to record subtitles here."
        )
        self.history_empty_lbl.setObjectName("EmptyState")
        self.history_empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.history_empty_lbl.setWordWrap(True)
        layout.addWidget(self.history_empty_lbl, stretch=1)

        self.history_table = QTableWidget(0, 5)
        self.history_table.setHorizontalHeaderLabels(
            ["Time", "Engines & Latency", "Hangul", "Romanization", "Translation"]
        )
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setWordWrap(True)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.verticalHeader().setDefaultSectionSize(46)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        hdr = self.history_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.history_table.hide()
        layout.addWidget(self.history_table, stretch=1)

        self.tabs.addTab(page, "History")

    def on_transcript_added(self, _entry: TranscriptEntry) -> None:
        self.refresh_history()

    def refresh_history(self) -> None:
        q = self.txt_history_search.text() if hasattr(self, "txt_history_search") else ""
        items = self.transcript_store.list_all(q)
        has_items = len(items) > 0
        self.history_empty_lbl.setVisible(not has_items)
        self.history_table.setVisible(has_items)
        if not has_items:
            self.history_table.setRowCount(0)
            return

        self.history_table.setRowCount(len(items))
        for i, e in enumerate(items):
            ts = datetime.fromtimestamp(e.timestamp_ms / 1000.0).strftime("%H:%M:%S")
            meta = (
                f"{e.stt_engine.short_name} ({e.stt_latency_ms}ms)\n"
                f"-> {e.translation_engine.short_name} ({e.translation_latency_ms}ms)"
            )
            self.history_table.setItem(i, 0, QTableWidgetItem(ts))
            self.history_table.setItem(i, 1, QTableWidgetItem(meta))
            self.history_table.setItem(i, 2, QTableWidgetItem(e.original_text))
            self.history_table.setItem(i, 3, QTableWidgetItem(e.romanized_text))
            self.history_table.setItem(i, 4, QTableWidgetItem(e.translated_text))
        self.history_table.resizeRowsToContents()

    def _export_history(self, ext: str) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            f"Export Transcript (.{ext})",
            str(Path.home() / f"transcript.{ext}"),
            f"*.{ext}",
        )
        if not path_str:
            return
        if ext == "srt":
            self.transcript_store.export_srt(Path(path_str))
        else:
            self.transcript_store.export_txt(Path(path_str))

    def _clear_history(self) -> None:
        self.transcript_store.clear()
        self.refresh_history()

    # ------------------------------------------------------------------ Sync & Events
    def _update_setting(self, **changes: object) -> None:
        if self._syncing_ui:
            return
        self.settings_repo.update(**changes)

    def _on_audio_source_changed(self) -> None:
        if self._syncing_ui:
            return
        mode = self.cmb_audio_source.currentData()
        s = self.settings_repo.update(audio_source=mode)
        self._update_conditional_rows(s)

    def _on_llm_backend_changed(self) -> None:
        if self._syncing_ui:
            return
        backend: LlmBackend = self.cmb_llm_backend.currentData()
        cur = self.settings_repo.get()
        updates: dict[str, object] = {
            "llm_backend": backend,
            "ollama_enabled": (backend == LlmBackend.OLLAMA),
        }
        cur_url = (cur.llm_api_base_url or "").strip()
        if backend == LlmBackend.LM_STUDIO and (not cur_url or "11434" in cur_url):
            updates["llm_api_base_url"] = backend.default_base_url
        elif backend == LlmBackend.OLLAMA and (not cur_url or "1234" in cur_url):
            updates["llm_api_base_url"] = backend.default_base_url
        elif backend == LlmBackend.CUSTOM_API and not cur_url:
            updates["llm_api_base_url"] = backend.default_base_url
        s = self.settings_repo.update(**updates)
        self._update_conditional_rows(s)

    def _on_api_model_edited(self) -> None:
        if self._syncing_ui:
            return
        self._update_setting(llm_api_model=self.cmb_api_model.currentText().strip())

    def _on_fetch_api_models(self) -> None:
        if self._api_thread is not None:
            return
        base_url = self.txt_api_url.text().strip() or self.settings_repo.get().llm_api_base_url
        api_key = self.txt_api_key.text().strip()
        self.btn_fetch_api_models.setEnabled(False)
        self.btn_fetch_api_models.setText("Checking...")
        self.llm_api_status_lbl.setText(f"Connecting to {normalize_openai_base_url(base_url)}...")
        self.llm_api_status_lbl.setStyleSheet(f"color: {TOKENS['focus_ring']}; font-size: 12px;")
        self.llm_api_status_lbl.show()

        def run_fetch() -> None:
            v1_base = normalize_openai_base_url(base_url)
            try:
                models = fetch_api_models(v1_base, api_key, timeout=4.0)
                if not self._closing:
                    self._api_models_done_sig.emit(models, v1_base, "")
            except Exception as exc:
                if not self._closing:
                    self._api_models_done_sig.emit(None, v1_base, str(exc))

        thread = threading.Thread(target=run_fetch, daemon=True, name="FetchApiModels")
        self._api_thread = thread
        thread.start()

    def _on_fetch_api_models_done(self, models: object, v1_base: str, err: str) -> None:
        self.btn_fetch_api_models.setEnabled(True)
        self.btn_fetch_api_models.setText("Fetch Models / Test")
        self._api_thread = None

        if err or not isinstance(models, list):
            tip = (
                f"Cannot connect to {v1_base} — make sure Local Server is started in LM Studio (or check URL)."
                if "1234" in v1_base
                else f"Cannot connect to {v1_base}: {err}"
            )
            self.llm_api_status_lbl.setText(tip)
            self.llm_api_status_lbl.setStyleSheet(f"color: {TOKENS['warning_fg']}; font-size: 12px;")
            self.llm_api_status_lbl.show()
            return

        current_text = self.cmb_api_model.currentText().strip()
        self._syncing_ui = True
        try:
            self.cmb_api_model.clear()
            for m in models:
                self.cmb_api_model.addItem(m, m)
            if current_text:
                self.cmb_api_model.setEditText(current_text)
            elif models:
                self.cmb_api_model.setCurrentIndex(0)
        finally:
            self._syncing_ui = False

        if not current_text and models:
            self._update_setting(llm_api_model=models[0], llm_api_base_url=v1_base)

        if models:
            self.llm_api_status_lbl.setText(f"Connected to {v1_base} — {len(models)} model(s) ready")
            self.llm_api_status_lbl.setStyleSheet(f"color: {TOKENS['success_fg']}; font-size: 12px; font-weight: 600;")
        else:
            self.llm_api_status_lbl.setText(
                f"Connected to {v1_base}, but no models are loaded yet. Load a model in LM Studio first."
            )
            self.llm_api_status_lbl.setStyleSheet(f"color: {TOKENS['warning_fg']}; font-size: 12px;")
        self.llm_api_status_lbl.show()

    def _on_output_dev_changed(self) -> None:
        if self._syncing_ui:
            return
        self.settings_repo.update(output_device_index=self.cmb_output_dev.currentData())

    def _on_input_dev_changed(self) -> None:
        if self._syncing_ui:
            return
        self.settings_repo.update(input_device_index=self.cmb_input_dev.currentData())

    def _on_app_pid_changed(self) -> None:
        if self._syncing_ui:
            return
        pid = self.cmb_app_pid.currentData()
        label = self.cmb_app_pid.currentText()
        self.settings_repo.update(target_app_pid=pid, target_app_name=label if pid else "")

    def _on_start_stop_clicked(self) -> None:
        if self.btn_start_stop.property("active"):
            self.stop_overlay_requested.emit()
        else:
            self.start_overlay_requested.emit()

    def sync_from_settings(self, s: AppSettings) -> None:
        self._syncing_ui = True
        try:
            self._select_combo_data(self.cmb_audio_source, s.audio_source)
            self._select_combo_data(self.cmb_output_dev, s.output_device_index)
            self._select_combo_data(self.cmb_input_dev, s.input_device_index)
            self._select_combo_data(self.cmb_app_pid, s.target_app_pid)
            self._select_combo_data(self.cmb_src_lang, s.source_language)
            self._select_combo_data(self.cmb_tgt_lang, s.target_language)
            self._select_combo_data(self.cmb_stt, s.stt_engine)
            self._select_combo_data(self.cmb_tr, s.translation_engine)
            self._select_combo_data(self.cmb_compute, s.compute_mode)
            self._select_combo_data(self.cmb_llm_backend, s.llm_backend)
            self._select_combo_data(self.cmb_llm_model, s.llm_model_id)

            self.chk_uncensored.setChecked(s.llm_uncensored_slang)
            self.txt_api_url.setText(s.llm_api_base_url)
            self.cmb_api_model.setEditText(s.llm_api_model)
            self.txt_api_key.setText(s.llm_api_key)

            self.spin_vad_silence.setValue(s.vad_min_silence_sec)
            self.spin_vad_max.setValue(s.vad_max_chunk_sec)
            self.spin_utterances.setValue(s.overlay_max_utterances)
            self.spin_font.setValue(s.overlay_font_size)
            self.spin_opacity.setValue(s.overlay_opacity)
            self.chk_orig.setChecked(s.show_original)
            self.chk_rom.setChecked(s.show_romanization)
            self.chk_lat.setChecked(s.show_latency_badge)
            self._update_conditional_rows(s)
        finally:
            self._syncing_ui = False

    def apply_pipeline_state(self, st: PipelineState) -> None:
        self.btn_start_stop.setProperty("active", st.is_overlay_active)
        if st.is_overlay_active:
            self.btn_start_stop.setText("Stop Floating Overlay")
            self.btn_start_stop.setObjectName("DangerBtn")
            self.btn_pause_dash.setEnabled(True)
            self.btn_pause_dash.setText("Resume" if st.is_paused else "Pause")
        else:
            self.btn_start_stop.setText("Start Floating Overlay")
            self.btn_start_stop.setObjectName("PrimaryBtn")
            self.btn_pause_dash.setEnabled(False)
            self.btn_pause_dash.setText("Pause")
        self.btn_start_stop.style().unpolish(self.btn_start_stop)
        self.btn_start_stop.style().polish(self.btn_start_stop)

        if st.error_message:
            dot_col = TOKENS["danger_fg"]
        elif st.is_paused:
            dot_col = TOKENS["warning_fg"]
        elif st.is_listening:
            dot_col = TOKENS["success_fg"]
        else:
            dot_col = TOKENS["text_muted"]
        self.live_status_dot.setStyleSheet(f"color: {dot_col}; font-size: 13px; padding-left: 8px;")

        msg = st.status_message
        if st.error_message:
            msg = f"{msg} — {st.error_message}"
        self.live_status_lbl.setText(msg)

    def apply_runtime_snapshot(self, snap: RuntimeResourceSnapshot) -> None:
        if snap.stt_is_on:
            self.stt_status_pill.setText(f"STT: ON · {snap.stt_name} ({snap.stt_device})")
            self.stt_status_pill.setStyleSheet(
                f"color: {TOKENS['success_fg']}; background-color: {TOKENS['success_bg']}; "
                f"border: 1px solid {TOKENS['success_border']}; border-radius: 6px; "
                "padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )
        else:
            self.stt_status_pill.setText(f"STT: OFF ({snap.stt_name})")
            self.stt_status_pill.setStyleSheet(
                f"color: {TOKENS['text_muted']}; background-color: {TOKENS['bg_input']}; "
                f"border: 1px solid {TOKENS['border_subtle']}; border-radius: 6px; "
                "padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )

        if snap.tr_is_on:
            if snap.tr_device == "API":
                self.tr_status_pill.setText(f"TR: API · {snap.tr_name}")
                fg, bg, br = "#93C5FD", "#17253D", "#28416B"
            else:
                self.tr_status_pill.setText(f"TR: ON · {snap.tr_name} ({snap.tr_device})")
                fg, bg, br = TOKENS["success_fg"], TOKENS["success_bg"], TOKENS["success_border"]
            self.tr_status_pill.setStyleSheet(
                f"color: {fg}; background-color: {bg}; border: 1px solid {br}; "
                "border-radius: 6px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )
        else:
            suffix = "Ready" if snap.tr_device == "API" else "OFF"
            self.tr_status_pill.setText(f"TR: {suffix} ({snap.tr_name})")
            self.tr_status_pill.setStyleSheet(
                f"color: {TOKENS['text_muted']}; background-color: {TOKENS['bg_input']}; "
                f"border: 1px solid {TOKENS['border_subtle']}; border-radius: 6px; "
                "padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )

        self.resource_pill.setText(f"RAM {snap.app_ram_mb:.0f} MB · CPU {snap.app_cpu_percent:.1f}%")
        self.btn_unload_models.setEnabled(snap.any_local_model_loaded)

    @staticmethod
    def _select_combo_data(cmb: QComboBox, target: object) -> None:
        idx = cmb.findData(target)
        if idx >= 0:
            cmb.setCurrentIndex(idx)
