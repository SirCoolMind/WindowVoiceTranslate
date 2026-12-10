"""Draggable, 8-edge resizable, always-on-top translucent subtitle overlay with scrollable history."""

from __future__ import annotations

import ctypes
from ctypes import wintypes

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from window_voice_translate.core.types import AppSettings, PipelineState
from window_voice_translate.ui.styles import TOKENS

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_FRAMECHANGED = 0x0020

RESIZE_MARGIN = 8
CORNER_GRAB = 18


def _set_win32_click_through(hwnd: int, click_through: bool) -> None:
    user32 = ctypes.windll.user32
    get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
    set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
    get_long.restype = ctypes.c_ssize_t
    set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    set_long.restype = ctypes.c_ssize_t

    style = get_long(hwnd, GWL_EXSTYLE)
    if click_through:
        style = style | WS_EX_TRANSPARENT | WS_EX_LAYERED
    else:
        style = style & ~WS_EX_TRANSPARENT
    set_long(hwnd, GWL_EXSTYLE, style)
    user32.SetWindowPos(
        hwnd,
        0,
        0,
        0,
        0,
        0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED,
    )


class OverlayWindow(QWidget):
    pause_clicked = Signal()
    cycle_source_clicked = Signal()
    cycle_stt_clicked = Signal()
    cycle_translation_clicked = Signal()
    cycle_compute_clicked = Signal()
    switch_to_mic_clicked = Signal()
    clear_clicked = Signal()
    font_size_delta = Signal(int)
    lock_toggled = Signal(bool)
    close_clicked = Signal()
    geometry_changed = Signal(int, int, int, int)

    def __init__(self, settings: AppSettings) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setMouseTracking(True)
        self.setMinimumSize(440, 150)

        self._settings = settings
        self._state = PipelineState()
        self._controls_expanded = True
        self._click_through = False
        self._user_scrolled_up = False
        self._suppress_scroll_track = False

        self._drag_offset: QPoint | None = None
        self._resize_edges = Qt.Edge(0)
        self._resize_start_global = QPoint()
        self._resize_start_geom = QRect()

        self.setGeometry(
            settings.overlay_x,
            settings.overlay_y,
            settings.overlay_width,
            max(150, settings.overlay_height),
        )

        self._build_ui()
        self.installEventFilter(self)
        self._refresh_render()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 14)
        root.setSpacing(6)

        # Header row (drag zone)
        header = QHBoxLayout()
        header.setSpacing(6)

        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet(
            f"color: {TOKENS['text_muted']}; font-size: 11px; background: transparent;"
        )
        header.addWidget(self.status_dot)

        self.engine_pill = QLabel("SenseVoice → NLLB")
        self.engine_pill.setStyleSheet(
            "color: #93C5FD; font-size: 11px; font-weight: 700; background: transparent;"
        )
        header.addWidget(self.engine_pill)

        self.latency_badge = QLabel("")
        self.latency_badge.setStyleSheet(
            "color: #6EE7B7; font-family: 'Cascadia Mono', 'Consolas', monospace; "
            "font-size: 10px; font-weight: 600; "
            "background-color: rgba(255,255,255,18); border: 1px solid rgba(255,255,255,24); "
            "border-radius: 5px; padding: 2px 7px;"
        )
        self.latency_badge.hide()
        header.addWidget(self.latency_badge)

        self.btn_latest = QPushButton("↓ Latest")
        self.btn_latest.setStyleSheet(
            "QPushButton { background-color: rgba(37,99,235,170); color: #FFFFFF; "
            "border: 1px solid rgba(96,165,250,200); border-radius: 6px; "
            "padding: 2px 8px; font-size: 10px; font-weight: 700; min-height: 14px; } "
            "QPushButton:hover { background-color: rgba(59,130,246,215); }"
        )
        self.btn_latest.setToolTip("Jump to latest live subtitle")
        self.btn_latest.hide()
        self.btn_latest.clicked.connect(self._jump_to_latest)
        header.addWidget(self.btn_latest)

        self.lock_badge = QLabel("LOCKED (Ctrl+Alt+L)")
        self.lock_badge.setStyleSheet(
            "color: #FDE68A; font-size: 10px; font-weight: 700; "
            "background-color: rgba(251,191,36,36); border: 1px solid rgba(251,191,36,80); "
            "border-radius: 5px; padding: 2px 7px;"
        )
        self.lock_badge.hide()
        header.addWidget(self.lock_badge)

        header.addStretch(1)

        btn_style = (
            "QPushButton { background-color: rgba(255,255,255,20); color: #E2E8F0; "
            "border: 1px solid rgba(255,255,255,22); border-radius: 6px; "
            "padding: 3px 9px; font-size: 11px; font-weight: 600; min-height: 14px; } "
            "QPushButton:hover { background-color: rgba(255,255,255,40); border-color: rgba(255,255,255,48); } "
            "QPushButton:disabled { color: rgba(226,232,240,85); background-color: rgba(255,255,255,8); "
            "border-color: rgba(255,255,255,10); }"
        )

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setStyleSheet(btn_style)
        self.btn_clear.setToolTip("Clear subtitle text from the overlay")
        self.btn_clear.setEnabled(False)
        self.btn_clear.clicked.connect(self._on_clear_clicked)
        header.addWidget(self.btn_clear)

        self.btn_lock = QPushButton("Lock")
        self.btn_lock.setStyleSheet(btn_style)
        self.btn_lock.setToolTip("Click-through lock (Ctrl+Alt+L to unlock)")
        self.btn_lock.clicked.connect(lambda: self.set_click_through(not self._click_through))
        header.addWidget(self.btn_lock)

        self.btn_collapse = QPushButton("Hide Bar")
        self.btn_collapse.setStyleSheet(btn_style)
        self.btn_collapse.clicked.connect(self._toggle_controls)
        header.addWidget(self.btn_collapse)

        self.btn_close = QPushButton("×")
        self.btn_close.setStyleSheet(
            "QPushButton { background-color: rgba(248,113,113,34); color: #FCA5A5; "
            "border: 1px solid rgba(248,113,113,55); border-radius: 6px; "
            "padding: 3px 9px; font-size: 13px; font-weight: 700; min-height: 14px; } "
            "QPushButton:hover { background-color: rgba(248,113,113,68); }"
        )
        self.btn_close.clicked.connect(self.close_clicked.emit)
        header.addWidget(self.btn_close)

        root.addLayout(header)

        # Silence warning banner
        self.silence_banner = QPushButton(
            "No audio detected — click here to switch to Microphone"
        )
        self.silence_banner.setStyleSheet(
            "QPushButton { background-color: rgba(120, 75, 0, 220); color: #FEF3C7; "
            "border: 1px solid #FBBF24; border-radius: 7px; padding: 6px 10px; "
            "text-align: left; font-size: 11px; font-weight: 600; }"
        )
        self.silence_banner.hide()
        self.silence_banner.clicked.connect(self.switch_to_mic_clicked.emit)
        root.addWidget(self.silence_banner)

        # Error banner
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(
            "color: #FCA5A5; font-size: 11px; background-color: rgba(127,29,29,90); "
            "border: 1px solid rgba(248,113,113,70); border-radius: 6px; padding: 4px 8px;"
        )
        self.error_label.hide()
        root.addWidget(self.error_label)

        # Scrollable subtitle history area (zero vertical clipping)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.scroll_area.viewport().setAutoFillBackground(False)
        self.scroll_area.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.scroll_area.setStyleSheet(
            """
            QScrollArea { background: transparent; border: none; }
            QScrollArea > QWidget > QWidget { background: transparent; }
            QScrollBar:vertical {
                background: transparent;
                width: 6px;
                margin: 2px 0px 2px 2px;
            }
            QScrollBar::handle:vertical {
                background: rgba(255, 255, 255, 58);
                min-height: 24px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical:hover {
                background: rgba(255, 255, 255, 115);
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
                height: 0px;
            }
            """
        )

        self.subtitle_container = QWidget()
        self.subtitle_container.setStyleSheet("background: transparent;")
        self.subtitle_container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.subtitle_layout = QVBoxLayout(self.subtitle_container)
        self.subtitle_layout.setContentsMargins(0, 0, 4, 0)
        self.subtitle_layout.setSpacing(6)
        self.scroll_area.setWidget(self.subtitle_container)

        sb = self.scroll_area.verticalScrollBar()
        sb.valueChanged.connect(self._on_scroll_value_changed)
        sb.rangeChanged.connect(self._on_scroll_range_changed)
        root.addWidget(self.scroll_area, stretch=1)

        # Collapsible mini toolbar
        self.toolbar_frame = QFrame()
        self.toolbar_frame.setStyleSheet("background: transparent;")
        tb = QHBoxLayout(self.toolbar_frame)
        tb.setContentsMargins(0, 2, 12, 0)
        tb.setSpacing(6)

        chip_style = (
            "QPushButton { background-color: rgba(255,255,255,22); color: #F0F4F8; "
            "border: 1px solid rgba(255,255,255,28); border-radius: 8px; "
            "padding: 4px 10px; font-size: 11px; font-weight: 600; min-height: 16px; } "
            "QPushButton:hover { background-color: rgba(255,255,255,44); border-color: rgba(147,197,253,110); }"
        )

        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setStyleSheet(chip_style)
        self.btn_pause.clicked.connect(self.pause_clicked.emit)
        tb.addWidget(self.btn_pause)

        self.btn_source = QPushButton("Src: System")
        self.btn_source.setStyleSheet(chip_style)
        self.btn_source.clicked.connect(self.cycle_source_clicked.emit)
        tb.addWidget(self.btn_source)

        self.btn_stt = QPushButton("STT: SenseVoice")
        self.btn_stt.setStyleSheet(chip_style)
        self.btn_stt.clicked.connect(self.cycle_stt_clicked.emit)
        tb.addWidget(self.btn_stt)

        self.btn_tr = QPushButton("TR: NLLB")
        self.btn_tr.setStyleSheet(chip_style)
        self.btn_tr.clicked.connect(self.cycle_translation_clicked.emit)
        tb.addWidget(self.btn_tr)

        self.btn_compute = QPushButton("Hybrid")
        self.btn_compute.setStyleSheet(chip_style)
        self.btn_compute.clicked.connect(self.cycle_compute_clicked.emit)
        tb.addWidget(self.btn_compute)

        tb.addStretch(1)

        self.btn_font_down = QPushButton("A-")
        self.btn_font_down.setStyleSheet(chip_style)
        self.btn_font_down.setToolTip("Decrease subtitle font size")
        self.btn_font_down.clicked.connect(lambda: self.font_size_delta.emit(-2))
        tb.addWidget(self.btn_font_down)

        self.btn_font_up = QPushButton("A+")
        self.btn_font_up.setStyleSheet(chip_style)
        self.btn_font_up.setToolTip("Increase subtitle font size")
        self.btn_font_up.clicked.connect(lambda: self.font_size_delta.emit(2))
        tb.addWidget(self.btn_font_up)

        root.addWidget(self.toolbar_frame)

    def _on_clear_clicked(self) -> None:
        self._user_scrolled_up = False
        self.btn_latest.hide()
        self.clear_clicked.emit()

    def _jump_to_latest(self) -> None:
        self._user_scrolled_up = False
        self.btn_latest.hide()
        self._scroll_to_bottom()

    def _on_scroll_value_changed(self, value: int) -> None:
        if self._suppress_scroll_track:
            return
        sb = self.scroll_area.verticalScrollBar()
        self._user_scrolled_up = sb.maximum() > 0 and (sb.maximum() - value) > 24
        self.btn_latest.setVisible(self._user_scrolled_up and len(self._state.subtitles) > 1)

    def _on_scroll_range_changed(self, _min: int, _max: int) -> None:
        if not self._user_scrolled_up:
            self._scroll_to_bottom()

    def _scroll_to_bottom(self) -> None:
        sb = self.scroll_area.verticalScrollBar()
        self._suppress_scroll_track = True
        try:
            sb.setValue(sb.maximum())
        finally:
            self._suppress_scroll_track = False

    def _toggle_controls(self) -> None:
        self._controls_expanded = not self._controls_expanded
        self.toolbar_frame.setVisible(self._controls_expanded)
        self.btn_collapse.setText("Hide Bar" if self._controls_expanded else "Bar")

    def set_click_through(self, enabled: bool) -> None:
        self._click_through = enabled
        self.lock_badge.setVisible(enabled)
        self.btn_lock.setText("Unlock" if enabled else "Lock")
        if enabled:
            self.unsetCursor()
        if self.isVisible():
            _set_win32_click_through(int(self.winId()), enabled)
        self.update()
        self.lock_toggled.emit(enabled)

    def is_click_through(self) -> bool:
        return self._click_through

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self._click_through:
            _set_win32_click_through(int(self.winId()), True)

    def apply_settings(self, settings: AppSettings) -> None:
        self._settings = settings
        self._refresh_render()
        self.update()

    def apply_state(self, state: PipelineState) -> None:
        self._state = state
        self._refresh_render()

    def _refresh_render(self) -> None:
        s = self._settings
        st = self._state

        if st.error_message:
            dot_col = TOKENS["danger_fg"]
        elif st.is_paused:
            dot_col = TOKENS["warning_fg"]
        elif st.is_listening:
            dot_col = TOKENS["success_fg"]
        else:
            dot_col = TOKENS["text_muted"]
        self.status_dot.setStyleSheet(f"color: {dot_col}; font-size: 11px; background: transparent;")

        self.engine_pill.setText(
            f"{s.stt_engine.short_name} → {s.translation_engine.short_name}"
        )
        if s.show_latency_badge and (st.stt_latency_ms > 0 or st.translation_latency_ms > 0):
            self.latency_badge.setText(f"STT {st.stt_latency_ms}ms · TR {st.translation_latency_ms}ms")
            self.latency_badge.show()
        else:
            self.latency_badge.hide()

        has_subs = len(st.subtitles) > 0
        self.btn_clear.setEnabled(has_subs)
        if not has_subs:
            self._user_scrolled_up = False
            self.btn_latest.hide()

        self.silence_banner.setVisible(st.is_silence_warning and not st.is_paused)
        if st.error_message:
            self.error_label.setText(st.error_message)
            self.error_label.show()
        else:
            self.error_label.hide()

        self.btn_pause.setText("Resume" if st.is_paused else "Pause")
        self.btn_source.setText(f"Src: {s.audio_source.short_label}")
        self.btn_stt.setText(f"STT: {s.stt_engine.short_name}")
        self.btn_tr.setText(f"TR: {s.translation_engine.short_name}")
        self.btn_compute.setText(s.compute_mode.short_label)

        while self.subtitle_layout.count():
            child = self.subtitle_layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        subs = st.subtitles
        if not subs:
            self.subtitle_layout.addStretch(1)
            placeholder = QLabel(
                "Paused — press Resume or Ctrl+Alt+P" if st.is_paused else st.status_message
            )
            placeholder.setWordWrap(True)
            placeholder.setStyleSheet(
                f"color: rgba(240,244,248,215); font-size: {s.overlay_font_size}px; "
                "font-family: 'Segoe UI', 'Malgun Gothic', sans-serif; "
                "font-weight: 500; background: transparent; padding: 4px 6px;"
            )
            self.subtitle_layout.addWidget(placeholder)
            return

        self.subtitle_layout.addStretch(1)
        total = len(subs)
        sub_font = max(12, s.overlay_font_size - 3)
        for idx, item in enumerate(subs):
            is_latest = idx == total - 1
            alpha = 1.0 if is_latest else 0.72

            block = QFrame()
            block.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            if is_latest:
                block.setStyleSheet(
                    "QFrame { background-color: rgba(255,255,255,13); "
                    "border: 1px solid rgba(255,255,255,20); border-radius: 9px; }"
                )
            else:
                block.setStyleSheet(
                    "QFrame { background: transparent; border: none; "
                    "border-bottom: 1px solid rgba(255,255,255,14); }"
                )

            bl = QVBoxLayout(block)
            bl.setContentsMargins(10, 7 if is_latest else 4, 10, 7 if is_latest else 6)
            bl.setSpacing(2)

            if s.show_original and item.original_text:
                lbl_ko = QLabel(item.original_text)
                lbl_ko.setWordWrap(True)
                lbl_ko.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                lbl_ko.setStyleSheet(
                    f"color: rgba(203,213,225,{int(230 * alpha)}); border: none; "
                    f"font-family: 'Malgun Gothic', 'Segoe UI', sans-serif; "
                    f"font-size: {sub_font}px; background: transparent;"
                )
                bl.addWidget(lbl_ko)

            if s.show_romanization and item.romanized_text:
                lbl_ro = QLabel(item.romanized_text)
                lbl_ro.setWordWrap(True)
                lbl_ro.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                lbl_ro.setStyleSheet(
                    f"color: rgba(253,230,138,{int(245 * alpha)}); border: none; "
                    f"font-family: 'Segoe UI', sans-serif; "
                    f"font-size: {sub_font}px; font-style: italic; background: transparent;"
                )
                bl.addWidget(lbl_ro)

            lbl_tr = QLabel(item.translated_text)
            lbl_tr.setWordWrap(True)
            lbl_tr.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            lbl_tr.setStyleSheet(
                f"color: rgba(240,244,248,{int(255 * alpha)}); border: none; "
                f"font-family: 'Segoe UI', 'Malgun Gothic', sans-serif; "
                f"font-size: {s.overlay_font_size}px; font-weight: 600; background: transparent;"
            )
            bl.addWidget(lbl_tr)
            self.subtitle_layout.addWidget(block)

        if not self._user_scrolled_up:
            QTimer.singleShot(0, self._scroll_to_bottom)

    # ------------------------------------------------------------------ Painting & 8-Edge Resize
    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        alpha = int(max(0.2, min(0.98, self._settings.overlay_opacity)) * 255)
        path = QPainterPath()
        rect = self.rect().adjusted(1, 1, -1, -1)
        path.addRoundedRect(rect, 14, 14)
        painter.fillPath(path, QColor(13, 17, 23, alpha))
        painter.setPen(QPen(QColor(255, 255, 255, 38), 1.0))
        painter.drawPath(path)

        # Subtle 3-stroke diagonal resize grip in bottom-right corner (visible even when bar hidden)
        if not self._click_through:
            painter.setPen(QPen(QColor(255, 255, 255, 115), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            w = self.width()
            h = self.height()
            for offset in (5, 9, 13):
                painter.drawLine(w - 4 - offset, h - 5, w - 5, h - 4 - offset)

    def _hit_test_edges(self, pos: QPoint) -> Qt.Edge:
        if self._click_through:
            return Qt.Edge(0)
        w = self.width()
        h = self.height()
        x = pos.x()
        y = pos.y()

        # Generous bottom-right corner hit zone matching the painted grip
        if x >= w - CORNER_GRAB and y >= h - CORNER_GRAB:
            return Qt.Edge.RightEdge | Qt.Edge.BottomEdge

        edges = Qt.Edge(0)
        if x <= RESIZE_MARGIN:
            edges |= Qt.Edge.LeftEdge
        elif x >= w - RESIZE_MARGIN:
            edges |= Qt.Edge.RightEdge
        if y <= RESIZE_MARGIN:
            edges |= Qt.Edge.TopEdge
        elif y >= h - RESIZE_MARGIN:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _update_cursor_for_edges(self, edges: Qt.Edge) -> None:
        if edges == (Qt.Edge.LeftEdge | Qt.Edge.TopEdge) or edges == (
            Qt.Edge.RightEdge | Qt.Edge.BottomEdge
        ):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif edges == (Qt.Edge.RightEdge | Qt.Edge.TopEdge) or edges == (
            Qt.Edge.LeftEdge | Qt.Edge.BottomEdge
        ):
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif edges in (Qt.Edge.LeftEdge, Qt.Edge.RightEdge):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif edges in (Qt.Edge.TopEdge, Qt.Edge.BottomEdge):
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self.unsetCursor()

    def eventFilter(self, obj, event):  # type: ignore[override]
        if obj is self and event.type() == QEvent.Type.HoverMove and not self._click_through:
            if not self._resize_edges and self._drag_offset is None:
                edges = self._hit_test_edges(event.position().toPoint())
                self._update_cursor_for_edges(edges)
        return super().eventFilter(obj, event)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() != Qt.MouseButton.LeftButton or self._click_through:
            return
        pos = event.position().toPoint()
        edges = self._hit_test_edges(pos)
        if edges != Qt.Edge(0):
            handle = self.windowHandle()
            if handle is not None and handle.startSystemResize(edges):
                event.accept()
                return
            self._resize_edges = edges
            self._resize_start_global = event.globalPosition().toPoint()
            self._resize_start_geom = self.geometry()
            event.accept()
            return

        handle = self.windowHandle()
        if handle is not None and handle.startSystemMove():
            event.accept()
            return
        self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._resize_edges != Qt.Edge(0) and (event.buttons() & Qt.MouseButton.LeftButton):
            delta = event.globalPosition().toPoint() - self._resize_start_global
            g = QRect(self._resize_start_geom)
            min_w = self.minimumWidth()
            min_h = self.minimumHeight()

            if self._resize_edges & Qt.Edge.LeftEdge:
                new_left = min(g.right() - min_w + 1, g.left() + delta.x())
                g.setLeft(new_left)
            if self._resize_edges & Qt.Edge.RightEdge:
                g.setWidth(max(min_w, g.width() + delta.x()))
            if self._resize_edges & Qt.Edge.TopEdge:
                new_top = min(g.bottom() - min_h + 1, g.top() + delta.y())
                g.setTop(new_top)
            if self._resize_edges & Qt.Edge.BottomEdge:
                g.setHeight(max(min_h, g.height() + delta.y()))

            self.setGeometry(g)
            event.accept()
            return

        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return

        edges = self._hit_test_edges(event.position().toPoint())
        self._update_cursor_for_edges(edges)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        changed = self._drag_offset is not None or self._resize_edges != Qt.Edge(0)
        self._drag_offset = None
        self._resize_edges = Qt.Edge(0)
        if changed:
            g = self.geometry()
            self.geometry_changed.emit(g.x(), g.y(), g.width(), g.height())
            event.accept()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        g = self.geometry()
        self.geometry_changed.emit(g.x(), g.y(), g.width(), g.height())
