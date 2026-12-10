"""Application controller: Tray icon, Dashboard, Overlay, Hotkeys, and Pipeline."""

from __future__ import annotations

import sys

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from window_voice_translate.core.cuda_env import configure_environment
from window_voice_translate.core.settings import SettingsRepository
from window_voice_translate.core.transcript_store import TranscriptStore
from window_voice_translate.core.types import AppSettings, ComputeMode, PipelineState
from window_voice_translate.engines.pipeline import TranslationPipeline
from window_voice_translate.models.manager import ModelManager
from window_voice_translate.ui.dashboard import DashboardWindow
from window_voice_translate.ui.hotkeys import GlobalHotkeyManager
from window_voice_translate.ui.overlay import OverlayWindow
from window_voice_translate.ui.styles import apply_dark_theme


def _create_app_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#2563EB"))
    painter.setPen(QColor("#93C5FD"))
    painter.drawRoundedRect(4, 4, 56, 56, 14, 14)
    painter.setPen(QColor("#FFFFFF"))
    font = painter.font()
    font.setBold(True)
    font.setPointSize(20)
    painter.setFont(font)
    painter.drawText(pix.rect(), 0x0084, "번")  # AlignCenter
    painter.end()
    return QIcon(pix)


class AppController(QObject):
    def __init__(self, qt_app: QApplication) -> None:
        super().__init__()
        self.qt_app = qt_app
        self.qt_app.setQuitOnLastWindowClosed(True)
        apply_dark_theme(self.qt_app)

        icon = _create_app_icon()
        self.qt_app.setWindowIcon(icon)

        self.settings_repo = SettingsRepository()
        self.model_manager = ModelManager()
        self.transcript_store = TranscriptStore()
        self.pipeline = TranslationPipeline(
            self.settings_repo,
            self.model_manager,
            self.transcript_store,
        )

        self.dashboard = DashboardWindow(
            self.settings_repo,
            self.model_manager,
            self.transcript_store,
        )
        self.overlay = OverlayWindow(self.settings_repo.get())

        self._geom_timer = QTimer(self)
        self._geom_timer.setSingleShot(True)
        self._geom_timer.setInterval(350)
        self._pending_geom: tuple[int, int, int, int] | None = None
        self._geom_timer.timeout.connect(self._flush_overlay_geometry)

        # Connect signals
        self.settings_repo.subscribe(self._on_settings_updated)
        self.pipeline.state_changed.connect(self._on_pipeline_state)
        self.pipeline.transcript_added.connect(self.dashboard.on_transcript_added)

        self.dashboard.start_overlay_requested.connect(self.start_overlay)
        self.dashboard.stop_overlay_requested.connect(self.stop_overlay)
        self.dashboard.toggle_pause_requested.connect(self.pipeline.toggle_pause)
        self.dashboard.unload_models_requested.connect(self.pipeline.unload_all_models)

        self.overlay.pause_clicked.connect(self.pipeline.toggle_pause)
        self.overlay.cycle_source_clicked.connect(self.pipeline.cycle_audio_source)
        self.overlay.cycle_stt_clicked.connect(self.pipeline.cycle_stt_engine)
        self.overlay.cycle_translation_clicked.connect(self.pipeline.cycle_translation_engine)
        self.overlay.cycle_compute_clicked.connect(self._cycle_compute_mode)
        self.overlay.switch_to_mic_clicked.connect(self.pipeline.switch_to_mic)
        self.overlay.clear_clicked.connect(self.pipeline.clear_subtitles)
        self.overlay.font_size_delta.connect(self._adjust_overlay_font)
        self.overlay.close_clicked.connect(self.stop_overlay)
        self.overlay.geometry_changed.connect(self._schedule_geometry_save)

        # Global hotkeys
        self.hotkeys = GlobalHotkeyManager()
        self.qt_app.installNativeEventFilter(self.hotkeys)
        self.hotkeys.register_all()
        self.hotkeys.pause_triggered.connect(self.pipeline.toggle_pause)
        self.hotkeys.toggle_overlay_triggered.connect(self._toggle_overlay_visibility)
        self.hotkeys.toggle_lock_triggered.connect(
            lambda: self.overlay.set_click_through(not self.overlay.is_click_through())
        )

        # System tray
        self.tray = QSystemTrayIcon(icon, self)
        tray_menu = QMenu()
        act_show = QAction("Show Dashboard", tray_menu)
        act_show.triggered.connect(self._show_dashboard)
        act_overlay = QAction("Show / Hide Overlay (Ctrl+Alt+H)", tray_menu)
        act_overlay.triggered.connect(self._toggle_overlay_visibility)
        act_pause = QAction("Pause / Resume (Ctrl+Alt+P)", tray_menu)
        act_pause.triggered.connect(self.pipeline.toggle_pause)
        act_unlock = QAction("Unlock Click-Through (Ctrl+Alt+L)", tray_menu)
        act_unlock.triggered.connect(lambda: self.overlay.set_click_through(False))
        act_quit = QAction("Quit", tray_menu)
        act_quit.triggered.connect(self.quit)

        tray_menu.addAction(act_show)
        tray_menu.addAction(act_overlay)
        tray_menu.addAction(act_pause)
        tray_menu.addAction(act_unlock)
        tray_menu.addSeparator()
        tray_menu.addAction(act_quit)
        self.tray.setContextMenu(tray_menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

        self._resource_timer = QTimer(self)
        self._resource_timer.setInterval(2000)
        self._resource_timer.timeout.connect(self._refresh_runtime_snapshot)
        self._resource_timer.start()
        self._refresh_runtime_snapshot()

        self.qt_app.aboutToQuit.connect(self.cleanup)

    def show_dashboard(self) -> None:
        self.dashboard.show()

    def start_overlay(self) -> None:
        self.overlay.show()
        self.overlay.raise_()
        self.pipeline.start_session()

    def stop_overlay(self) -> None:
        self.pipeline.stop_session()
        self.overlay.set_click_through(False)
        self.overlay.hide()

    def _toggle_overlay_visibility(self) -> None:
        if self.overlay.isVisible():
            self.overlay.hide()
        else:
            if not self.pipeline.get_state().is_overlay_active:
                self.start_overlay()
            else:
                self.overlay.show()
                self.overlay.raise_()

    def _cycle_compute_mode(self) -> None:
        order = list(ComputeMode)
        cur = self.settings_repo.get().compute_mode
        nxt = order[(order.index(cur) + 1) % len(order)]
        self.settings_repo.update(compute_mode=nxt)

    def _adjust_overlay_font(self, delta: int) -> None:
        cur = self.settings_repo.get().overlay_font_size
        nxt = max(12, min(36, cur + delta))
        if nxt != cur:
            self.settings_repo.update(overlay_font_size=nxt)

    def _schedule_geometry_save(self, x: int, y: int, w: int, h: int) -> None:
        self._pending_geom = (x, y, w, h)
        self._geom_timer.start()

    def _flush_overlay_geometry(self) -> None:
        if self._pending_geom is None:
            return
        x, y, w, h = self._pending_geom
        self._pending_geom = None
        self.settings_repo.update(
            overlay_x=x,
            overlay_y=y,
            overlay_width=w,
            overlay_height=h,
        )

    def _refresh_runtime_snapshot(self) -> None:
        self.dashboard.apply_runtime_snapshot(self.pipeline.get_runtime_snapshot())

    def _on_settings_updated(self, s: AppSettings) -> None:
        self.dashboard.sync_from_settings(s)
        self.overlay.apply_settings(s)
        self._refresh_runtime_snapshot()

    def _on_pipeline_state(self, st: PipelineState) -> None:
        self.dashboard.apply_pipeline_state(st)
        self.overlay.apply_state(st)
        self._refresh_runtime_snapshot()

    def _show_dashboard(self) -> None:
        self.dashboard.showNormal()
        self.dashboard.activateWindow()
        self.dashboard.raise_()

    def _on_tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._show_dashboard()

    def cleanup(self) -> None:
        self._resource_timer.stop()
        self.hotkeys.unregister_all()
        self.dashboard.cancel_all_background_tasks()
        self.pipeline.release()
        self.tray.hide()

    def quit(self) -> None:
        self.cleanup()
        self.qt_app.quit()


def run_app() -> int:
    configure_environment()
    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("WindowVoiceTranslate")
    controller = AppController(qt_app)
    controller.show_dashboard()
    return qt_app.exec()
