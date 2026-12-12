"""Keyboard shortcuts for the main window, kept together so the README table stays in step."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QPushButton, QTabWidget, QWidget

SEQUENCES = {
    "run": "Ctrl+R",
    "batch": "Ctrl+B",
    "cancel": "Ctrl+.",
    "refresh": "F5",
}
TAB_COUNT = 8


def install(window: QWidget, buttons: dict[str, QPushButton], tabs: QTabWidget) -> dict[str, QAction]:
    """Bind each shortcut to a button's click, so a disabled button ignores its key like a click."""
    actions = {}
    for name, sequence in SEQUENCES.items():
        actions[name] = _action(window, name.capitalize(), sequence, buttons[name].click)
    for index in range(TAB_COUNT):
        actions[f"tab{index + 1}"] = _action(window, f"Tab {index + 1}", f"Ctrl+{index + 1}", _switcher(tabs, index))
    for name, button in buttons.items():
        button.setToolTip(SEQUENCES[name])
    return actions


def _switcher(tabs: QTabWidget, index: int) -> Callable[[], None]:
    return lambda: tabs.setCurrentIndex(index)


def _action(window: QWidget, text: str, sequence: str, slot: Callable[[], None]) -> QAction:
    action = QAction(text, window)
    action.setShortcut(QKeySequence(sequence))
    # triggered passes a checked flag that none of the slots want.
    action.triggered.connect(lambda *_: slot())
    window.addAction(action)
    return action
