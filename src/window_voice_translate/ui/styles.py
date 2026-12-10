"""Restrained Dark Studio design tokens, Fusion dark QPalette, QSS, and Win32 dark title bar."""

from __future__ import annotations

import ctypes
from pathlib import Path

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget

_ICONS_DIR = Path(__file__).resolve().parent / "icons"

TOKENS = {
    "bg_canvas": "#0D1117",
    "bg_surface": "#151B24",
    "bg_elevated": "#1B2330",
    "bg_input": "#0B0F15",
    "bg_hover": "#1E2736",
    "border_subtle": "#242E3E",
    "border_interactive": "#334155",
    "border_hover": "#475569",
    "focus_ring": "#58A6FF",
    "text_primary": "#F0F4F8",
    "text_secondary": "#B6C2D2",
    "text_muted": "#8291A6",
    "accent": "#3B82F6",
    "accent_primary": "#2563EB",
    "accent_hover": "#1D4ED8",
    "success_fg": "#34D399",
    "success_bg": "#0F2A1F",
    "success_border": "#1F5E42",
    "warning_fg": "#FBBF24",
    "warning_bg": "#2C200B",
    "warning_border": "#714B12",
    "danger_fg": "#FCA5A5",
    "danger_bg": "#2E1418",
    "danger_border": "#7F1D1D",
    "romanization": "#FDE68A",
}


def _icon_uri(filename: str) -> str:
    return (_ICONS_DIR / filename).as_posix()


def enable_dark_title_bar(widget: QWidget) -> None:
    """Ask Windows 11 DWM to paint the native window frame & title bar dark."""
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi
        val = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (Win11 / Win10 1903+)
            res = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(val),
                ctypes.sizeof(val),
            )
            if res == 0:
                break
    except Exception:
        pass


def build_dark_palette() -> QPalette:
    pal = QPalette()
    c_canvas = QColor(TOKENS["bg_canvas"])
    c_surface = QColor(TOKENS["bg_surface"])
    c_input = QColor(TOKENS["bg_input"])
    c_hover = QColor(TOKENS["bg_hover"])
    c_text = QColor(TOKENS["text_primary"])
    c_sec = QColor(TOKENS["text_secondary"])
    c_muted = QColor(TOKENS["text_muted"])
    c_accent = QColor(TOKENS["accent_primary"])

    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        pal.setColor(group, QPalette.ColorRole.Window, c_canvas)
        pal.setColor(group, QPalette.ColorRole.WindowText, c_text)
        pal.setColor(group, QPalette.ColorRole.Base, c_input)
        pal.setColor(group, QPalette.ColorRole.AlternateBase, c_surface)
        pal.setColor(group, QPalette.ColorRole.ToolTipBase, c_hover)
        pal.setColor(group, QPalette.ColorRole.ToolTipText, c_text)
        pal.setColor(group, QPalette.ColorRole.Text, c_text)
        pal.setColor(group, QPalette.ColorRole.Button, c_surface)
        pal.setColor(group, QPalette.ColorRole.ButtonText, c_text)
        pal.setColor(group, QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
        pal.setColor(group, QPalette.ColorRole.Highlight, c_accent)
        pal.setColor(group, QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
        pal.setColor(group, QPalette.ColorRole.Link, QColor(TOKENS["focus_ring"]))
        pal.setColor(group, QPalette.ColorRole.PlaceholderText, c_muted)

    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Window, c_canvas)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, c_muted)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, c_input)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, c_muted)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, c_surface)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, c_muted)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.PlaceholderText, c_sec)
    return pal


def build_stylesheet() -> str:
    chev_down = _icon_uri("chevron-down.svg")
    chev_up = _icon_uri("chevron-up.svg")
    check_svg = _icon_uri("check.svg")
    t = TOKENS

    return f"""
    QMainWindow, QDialog, QMessageBox, QWidget#DashboardRoot, QWidget#ScrollPage {{
        background-color: {t["bg_canvas"]};
        color: {t["text_primary"]};
        font-family: "Segoe UI", "Malgun Gothic", sans-serif;
        font-size: 13px;
    }}

    QLabel {{
        background: transparent;
        color: {t["text_primary"]};
    }}
    QLabel#FieldLabel {{
        color: {t["text_secondary"]};
        font-weight: 500;
    }}
    QLabel#MutedLabel {{
        color: {t["text_muted"]};
        font-size: 12px;
    }}
    QLabel#SectionTitle {{
        color: {t["text_primary"]};
        font-size: 14px;
        font-weight: 700;
    }}
    QLabel#SectionSub {{
        color: {t["text_muted"]};
        font-size: 12px;
    }}
    QLabel#EmptyState {{
        color: {t["text_muted"]};
        font-size: 13px;
        padding: 36px 20px;
        background-color: {t["bg_surface"]};
        border: 1px dashed {t["border_subtle"]};
        border-radius: 10px;
    }}

    QFrame#Card {{
        background-color: {t["bg_surface"]};
        border: 1px solid {t["border_subtle"]};
        border-radius: 12px;
    }}
    QFrame#CardDivider {{
        background-color: #222C3B;
        min-height: 1px;
        max-height: 1px;
        border: none;
    }}

    QTabWidget::pane {{
        border: 1px solid {t["border_subtle"]};
        border-radius: 12px;
        background-color: {t["bg_canvas"]};
        margin-top: -1px;
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {t["text_muted"]};
        padding: 10px 18px;
        margin-right: 4px;
        border-bottom: 2px solid transparent;
        font-weight: 600;
        font-size: 13px;
    }}
    QTabBar::tab:hover:!selected {{
        color: {t["text_primary"]};
        background-color: {t["bg_surface"]};
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
    }}
    QTabBar::tab:selected {{
        color: {t["focus_ring"]};
        background-color: {t["bg_surface"]};
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        border-bottom: 2px solid {t["accent"]};
    }}

    QPushButton {{
        background-color: {t["bg_elevated"]};
        color: {t["text_primary"]};
        border: 1px solid {t["border_interactive"]};
        border-radius: 8px;
        padding: 7px 14px;
        font-weight: 600;
        min-height: 18px;
    }}
    QPushButton:hover {{
        background-color: #242F42;
        border-color: {t["border_hover"]};
    }}
    QPushButton:pressed {{
        background-color: {t["bg_surface"]};
    }}
    QPushButton:focus {{
        border-color: {t["focus_ring"]};
    }}
    QPushButton:disabled {{
        color: #5E6A7C;
        background-color: #121720;
        border-color: #1F2735;
    }}
    QPushButton#PrimaryBtn {{
        background-color: {t["accent_primary"]};
        border-color: {t["accent"]};
        color: #FFFFFF;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {t["accent_hover"]};
        border-color: {t["focus_ring"]};
    }}
    QPushButton#PrimaryBtn:disabled {{
        background-color: #17253D;
        border-color: #223557;
        color: #6B82A6;
    }}
    QPushButton#DangerBtn {{
        background-color: {t["danger_bg"]};
        border-color: {t["danger_border"]};
        color: {t["danger_fg"]};
    }}
    QPushButton#DangerBtn:hover {{
        background-color: #451B21;
        border-color: #B91C1C;
    }}
    QPushButton#GhostBtn {{
        background-color: transparent;
        border-color: {t["border_subtle"]};
        color: {t["text_secondary"]};
    }}
    QPushButton#GhostBtn:hover {{
        background-color: {t["bg_hover"]};
        color: {t["text_primary"]};
    }}

    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {t["bg_input"]};
        color: {t["text_primary"]};
        border: 1px solid {t["border_interactive"]};
        border-radius: 8px;
        padding: 6px 10px;
        min-height: 22px;
        selection-background-color: {t["accent_primary"]};
        selection-color: #FFFFFF;
    }}
    QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
        border-color: {t["border_hover"]};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {t["focus_ring"]};
    }}

    QComboBox {{
        padding-right: 28px;
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 26px;
        border-left: 1px solid {t["border_subtle"]};
        border-top-right-radius: 8px;
        border-bottom-right-radius: 8px;
        background-color: transparent;
    }}
    QComboBox::down-arrow {{
        image: url({chev_down});
        width: 12px;
        height: 12px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {t["bg_elevated"]};
        color: {t["text_primary"]};
        border: 1px solid {t["border_interactive"]};
        selection-background-color: {t["accent_primary"]};
        selection-color: #FFFFFF;
        outline: 0px;
        padding: 4px;
    }}

    QSpinBox, QDoubleSpinBox {{
        padding-right: 22px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 20px;
        border-left: 1px solid {t["border_subtle"]};
        border-top-right-radius: 7px;
        background: transparent;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 20px;
        border-left: 1px solid {t["border_subtle"]};
        border-bottom-right-radius: 7px;
        background: transparent;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: {t["bg_hover"]};
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url({chev_up});
        width: 9px;
        height: 9px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url({chev_down});
        width: 9px;
        height: 9px;
    }}

    QCheckBox {{
        spacing: 8px;
        color: {t["text_primary"]};
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {t["border_interactive"]};
        background-color: {t["bg_input"]};
    }}
    QCheckBox::indicator:hover {{
        border-color: {t["focus_ring"]};
    }}
    QCheckBox::indicator:checked {{
        background-color: {t["accent_primary"]};
        border-color: {t["accent"]};
        image: url({check_svg});
    }}

    QScrollArea {{
        border: none;
        background-color: {t["bg_canvas"]};
    }}
    QScrollBar:vertical {{
        background: {t["bg_canvas"]};
        width: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: #2A3547;
        min-height: 28px;
        border-radius: 5px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: #3E4E68;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: {t["bg_canvas"]};
        height: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: #2A3547;
        min-width: 28px;
        border-radius: 5px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: #3E4E68;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
        width: 0px;
    }}

    QTableWidget {{
        background-color: {t["bg_input"]};
        alternate-background-color: #111722;
        gridline-color: #1E2736;
        color: {t["text_primary"]};
        border: 1px solid {t["border_subtle"]};
        border-radius: 10px;
        selection-background-color: #1E3A5F;
        selection-color: #FFFFFF;
        outline: 0px;
    }}
    QTableWidget::item {{
        padding: 8px 10px;
        border-bottom: 1px solid #1A2230;
    }}
    QHeaderView::section {{
        background-color: {t["bg_surface"]};
        color: {t["text_secondary"]};
        padding: 8px 10px;
        border: none;
        border-bottom: 1px solid {t["border_subtle"]};
        border-right: 1px solid #1C2432;
        font-weight: 600;
        font-size: 12px;
    }}

    QProgressBar {{
        background-color: {t["bg_input"]};
        border: 1px solid {t["border_subtle"]};
        border-radius: 6px;
        text-align: center;
        color: {t["text_primary"]};
        font-size: 11px;
        min-height: 16px;
        max-height: 16px;
    }}
    QProgressBar::chunk {{
        background-color: {t["accent"]};
        border-radius: 5px;
    }}

    QMenu {{
        background-color: {t["bg_elevated"]};
        color: {t["text_primary"]};
        border: 1px solid {t["border_interactive"]};
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 18px;
        border-radius: 5px;
    }}
    QMenu::item:selected {{
        background-color: {t["accent_primary"]};
        color: #FFFFFF;
    }}
    QToolTip {{
        background-color: {t["bg_elevated"]};
        color: {t["text_primary"]};
        border: 1px solid {t["border_interactive"]};
        padding: 4px 8px;
        border-radius: 6px;
    }}
    """


def apply_dark_theme(app: QApplication) -> None:
    """Force Qt Fusion style, dark QPalette, and unified QSS to prevent Windows Light Mode bleed."""
    app.setStyle("Fusion")
    app.setPalette(build_dark_palette())
    app.setStyleSheet(build_stylesheet())
