"""Regenerate the README screenshots against the in-process mock server.

    python docs/make_screenshots.py

Runs two models over four tiny cases, compares them with synthetic ground truth so the Dice
differs per model and per case, then saves one PNG per tab into docs/. Needs a desktop session:
the offscreen platform has no fonts, so text would not render.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
WORK_DIR = Path(tempfile.mkdtemp(prefix="unet-shots-"))
# Settings, logs and the window must all see the temp folder before anything imports Qt.
os.environ["XDG_CONFIG_HOME"] = str(WORK_DIR / "config")
os.environ.setdefault("QT_QPA_PLATFORM", "windows")

from PySide6.QtCore import QDeadlineTimer, QEventLoop
from PySide6.QtWidgets import QApplication

from mock_server import NRRD_HEADER, MockMonaiLabel
from unet_inference_client import slicer_view, theme
from unet_inference_client.app import MainWindow
from unet_inference_client.config import Settings

MODEL_A, MODEL_B = "deepedit_seg", "deepedit_seg_v2"
CASES = {"CASE_001": True, "CASE_002": True, "CASE_003": False, "CASE_004": True}
SLICER = Path(r"C:\Program Files\Slicer 5.12.3\Slicer.exe")
TABS = ["setup", "run", "batch", "results", "compare", "models", "server", "settings"]


def mask(start: int, length: int) -> bytes:
    """A 4x4x4 label map with `length` voxels set, starting at flat index `start`."""
    voxels = bytearray(64)
    voxels[start:start + length] = b"\x01" * length
    return NRRD_HEADER.encode() + bytes(voxels)


def wait_until(condition, timeout_ms: int = 30000) -> None:
    deadline = QDeadlineTimer(timeout_ms)
    while not condition():
        if deadline.hasExpired():
            raise TimeoutError("The window did not finish in time.")
        QApplication.processEvents(QEventLoop.AllEvents, 50)


def write_ground_truth(studies: Path) -> None:
    labels = studies / "labels" / "final"
    labels.mkdir(parents=True)
    for index, (case_id, has_label) in enumerate(CASES.items()):
        if has_label:
            (labels / f"{case_id}.nrrd").write_bytes(mask(21 + index, 22))


def run_batch(window: MainWindow, mock: MockMonaiLabel, model: str, prediction: bytes) -> None:
    window.settings.model = model
    mock.infer_response = prediction
    window.refresh()
    wait_until(lambda: window.status_thread is None)
    window._set_all_checked(True)
    window.start_batch()
    wait_until(lambda: not window.inference_busy)


def main() -> None:
    os.chdir(WORK_DIR)
    write_ground_truth(WORK_DIR / "studies")
    mock = MockMonaiLabel(models=(MODEL_A, MODEL_B), cases=CASES)
    try:
        mock.start(port=8000)
    except OSError:
        mock.start()
    # The real finder would print this machine's home folder on the Setup and Settings tabs.
    slicer_view.find_slicer = lambda: SLICER

    app = QApplication(sys.argv)
    app.setStyleSheet(theme.stylesheet())
    settings = Settings(server_url=mock.url, model=MODEL_A, results_dir="results", studies_dir="studies")
    window = MainWindow(settings)
    window.show()
    wait_until(lambda: window.setup_tab.worker_thread is None)

    run_batch(window, mock, MODEL_A, mask(21, 22))
    run_batch(window, mock, MODEL_B, mask(26, 20))
    window.compare_tab.compare_all()
    wait_until(lambda: not window.compare_tab.busy)
    window.reload_results()

    for index, name in enumerate(TABS):
        window.tabs.setCurrentIndex(index)
        QApplication.processEvents(QEventLoop.AllEvents, 200)
        target = ROOT / "docs" / f"{name}.png"
        window.grab().save(str(target))
        print(f"saved {target.relative_to(ROOT)}")

    window.close()
    mock.stop()


if __name__ == "__main__":
    main()
