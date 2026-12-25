"""Help dialog listing the keyboard shortcuts, built from the table in shortcuts.py."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QGridLayout, QLabel, QVBoxLayout, QWidget

from unet_inference_client import shortcuts, theme


class ShortcutsDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        self.rows = shortcuts.table()

        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(8)
        for row, (keys, description) in enumerate(self.rows):
            key_label = QLabel(keys)
            theme.set_role(key_label, theme.ROLE_ACCENT)
            theme.set_mono(key_label)
            grid.addWidget(key_label, row, 0)
            grid.addWidget(QLabel(description), row, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout()
        layout.setContentsMargins(20, 16, 20, 16)
        layout.addLayout(grid)
        layout.addSpacing(8)
        layout.addWidget(buttons)
        self.setLayout(layout)


def show(parent: QWidget) -> ShortcutsDialog:
    dialog = ShortcutsDialog(parent)
    dialog.open()
    return dialog
