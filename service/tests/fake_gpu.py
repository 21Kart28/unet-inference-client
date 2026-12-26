"""The repo's mock MONAI Label server, plus a gate, scripted answers and a count of overlapping scans."""

from __future__ import annotations

import threading
from collections import deque

from mock_server import MockMonaiLabel


class FakeGpu(MockMonaiLabel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gate = threading.Event()  # Clear it to hold a scan open, set it to let the scan finish.
        self.gate.set()
        self.script: deque[int | bytes] = deque()  # An HTTP status or a body for each coming scan.
        self.active = 0
        self.most_active = 0
        self._changed = threading.Condition()

    def infer(self, model, image):
        with self._changed:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
            step = self.script.popleft() if self.script else None
        try:
            self.gate.wait(30)
            answer = super().infer(model, image)
            if isinstance(step, int):
                return step, b""
            return answer if step is None else (200, step)
        finally:
            with self._changed:
                self.active -= 1
                self._changed.notify_all()

    def before_info(self):
        # The real server runs scans on its event loop, so /info/ hangs until the scan ends.
        with self._changed:
            self._changed.wait_for(lambda: self.active == 0, 30)
