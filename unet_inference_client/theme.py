"""Dark and light palettes and the stylesheet built from them, scaled to the chosen text size."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QApplication, QWidget

if TYPE_CHECKING:
    from unet_inference_client.config import Settings


@dataclass(frozen=True)
class Palette:
    background: str
    surface: str
    surface_alt: str
    border: str
    text: str
    text_dim: str
    cyan: str
    amber: str
    green: str
    red: str
    selection: str
    hover: str
    disabled_text: str
    disabled_border: str


DARK = Palette(
    background="#0d1117",
    surface="#161b22",
    surface_alt="#1a2029",
    border="#30363d",
    text="#e6edf3",
    text_dim="#8b949e",
    cyan="#39d3d3",
    amber="#f2a33c",
    green="#3fb950",
    red="#f85149",
    selection="#1b2b20",
    hover="#1f242c",
    disabled_text="#484f58",
    disabled_border="#21262d",
)

LIGHT = Palette(
    background="#f6f8fa",
    surface="#ffffff",
    surface_alt="#f3f5f7",
    border="#d0d7de",
    text="#1f2328",
    text_dim="#59636e",
    cyan="#0f8b8b",
    amber="#b35c00",
    green="#1a7f37",
    red="#cf222e",
    selection="#dafbe1",
    hover="#eaeef2",
    disabled_text="#8c959f",
    disabled_border="#e1e4e8",
)

PALETTES = {"Dark": DARK, "Light": LIGHT}
TEXT_SIZES = {"Normal": 13, "Large": 15, "Larger": 17}

# Label roles, set with set_role(), so one stylesheet colours every status text.
ROLE_DIM, ROLE_OK, ROLE_WARN, ROLE_ERROR, ROLE_ACCENT = "dim", "ok", "warn", "error", "accent"

_active = DARK


def palette(name: str) -> Palette:
    return PALETTES.get(name, DARK)


def active() -> Palette:
    """The palette the window is showing, for colours set in code such as table cell text."""
    return _active


def activate(theme: str) -> Palette:
    global _active
    _active = palette(theme)
    return _active


def apply(app: QApplication, settings: Settings) -> None:
    activate(settings.theme)
    app.setStyleSheet(stylesheet(settings.theme, settings.text_size))


def set_role(widget: QWidget, role: str | None) -> None:
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def set_mono(widget: QWidget) -> None:
    widget.setProperty("mono", True)


def stylesheet(theme: str = "Dark", text_size: str = "Normal") -> str:
    p = palette(theme)
    base = TEXT_SIZES.get(text_size, TEXT_SIZES["Normal"])
    return f"""
QWidget {{
    background-color: {p.background};
    color: {p.text};
    font-size: {base}px;
}}
QTabWidget::pane {{
    border: 1px solid {p.border};
    border-radius: 6px;
    background-color: {p.surface};
    top: -1px;
}}
QTabBar::tab {{
    background-color: transparent;
    color: {p.text_dim};
    padding: 7px 18px;
    border: 1px solid transparent;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}
QTabBar::tab:selected {{
    background-color: {p.surface};
    color: {p.cyan};
    border: 1px solid {p.border};
    border-bottom-color: {p.surface};
}}
QTabBar::tab:hover:!selected {{
    color: {p.text};
}}
QPushButton {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 5px;
    padding: 6px 14px;
    color: {p.text};
}}
QPushButton:hover:enabled {{
    border-color: {p.green};
    color: {p.green};
}}
QPushButton:disabled {{
    color: {p.disabled_text};
    border-color: {p.disabled_border};
}}
QLineEdit, QComboBox, QPlainTextEdit, QListWidget {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 5px;
    padding: 5px;
    selection-background-color: {p.selection};
    selection-color: {p.green};
}}
QLineEdit:focus, QComboBox:focus {{
    border-color: {p.green};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    selection-background-color: {p.selection};
    selection-color: {p.green};
}}
QPlainTextEdit {{
    font-family: monospace;
    font-size: {base - 1}px;
}}
QListWidget::item {{
    padding: 3px;
}}
QListWidget::item:hover {{
    background-color: {p.hover};
}}
QProgressBar {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 5px;
    height: 8px;
    text-align: center;
    color: {p.text_dim};
}}
QProgressBar::chunk {{
    background-color: {p.amber};
    border-radius: 4px;
}}
QHeaderView::section {{
    background-color: {p.surface};
    color: {p.text_dim};
    border: none;
    border-bottom: 1px solid {p.border};
    padding: 6px;
}}
QTableWidget {{
    background-color: {p.surface};
    alternate-background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-radius: 6px;
    gridline-color: {p.border};
}}
QTableWidget::item:selected {{
    background-color: {p.selection};
    color: {p.green};
}}
QCheckBox {{
    spacing: 7px;
}}
QCheckBox::indicator, QListWidget::indicator {{
    width: {base + 1}px;
    height: {base + 1}px;
    border: 1px solid {p.text_dim};
    border-radius: 3px;
    background-color: {p.background};
}}
QCheckBox::indicator:hover, QListWidget::indicator:hover {{
    border-color: {p.green};
}}
QCheckBox::indicator:checked, QListWidget::indicator:checked {{
    background-color: {p.green};
    border-color: {p.green};
}}
QScrollBar:vertical {{
    background: {p.background};
    width: 10px;
}}
QScrollBar::handle:vertical {{
    background: {p.border};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0px;
}}
QLabel#caseTimer, QLabel#headline {{
    font-size: {base + 2}px;
}}
QLabel#checkDot {{
    font-size: {base + 3}px;
}}
QLabel#emptyHint {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 6px;
    padding: 24px;
}}
QFrame#statusStrip, QFrame#metricsBox {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 6px;
}}
QFrame#statusStrip QLabel, QFrame#metricsBox QLabel {{
    background-color: transparent;
}}
QLabel[role="{ROLE_DIM}"] {{
    color: {p.text_dim};
}}
QLabel[role="{ROLE_OK}"] {{
    color: {p.green};
}}
QLabel[role="{ROLE_WARN}"] {{
    color: {p.amber};
}}
QLabel[role="{ROLE_ERROR}"] {{
    color: {p.red};
}}
QLabel[role="{ROLE_ACCENT}"] {{
    color: {p.cyan};
}}
QLabel[mono="true"] {{
    font-family: monospace;
}}
"""
