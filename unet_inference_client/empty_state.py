"""A centred hint that stands in for a table or list while it has nothing to show."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QStackedWidget, QWidget

from unet_inference_client import theme


class EmptyState(QStackedWidget):
    def __init__(self, content: QWidget, hint: str):
        super().__init__()
        self.content = content
        self.hint_label = QLabel(hint)
        self.hint_label.setObjectName("emptyHint")
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint_label.setWordWrap(True)
        theme.set_role(self.hint_label, theme.ROLE_DIM)
        self.addWidget(self.hint_label)
        self.addWidget(content)

    def set_empty(self, empty: bool, hint: str | None = None) -> None:
        if hint is not None:
            self.hint_label.setText(hint)
        self.setCurrentWidget(self.hint_label if empty else self.content)

    @property
    def showing_hint(self) -> bool:
        return self.currentWidget() is self.hint_label
