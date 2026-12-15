"""Keyboard shortcuts for the main window, kept together so the README table and the help dialog stay in step."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QPushButton, QTabWidget, QWidget

SHORTCUTS = {
    "run": ("Ctrl+R", "Run inference on the selected case"),
    "batch": ("Ctrl+B", "Run the batch"),
    "cancel": ("Ctrl+.", "Cancel the running batch"),
    "refresh": ("F5", "Refresh the server status and case list"),
    "help": ("F1", "Show this list of shortcuts"),
}
SEQUENCES = {name: sequence for name, (sequence, _) in SHORTCUTS.items()}
TAB_COUNT = 8
TAB_ROW = (f"Ctrl+1 to Ctrl+{TAB_COUNT}", "Switch tab, in the order shown")


def table() -> list[tuple[str, str]]:
    """Every shortcut as (keys, what it does), in the order the help dialog and README show them."""
    return [(sequence, description) for sequence, description in SHORTCUTS.values()] + [TAB_ROW]


def install(window: QWidget, buttons: dict[str, QPushButton], tabs: QTabWidget) -> dict[str, QAction]:
    """Bind each shortcut to a button's click, so a disabled button ignores its key like a click."""
    actions = {}
    for name, (sequence, description) in SHORTCUTS.items():
        actions[name] = _action(window, description, sequence, buttons[name].click)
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
