import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from mock_server import MockMonaiLabel
from unet_inference_client.backend import MonaiLabelBackend
from unet_inference_client import config
from unet_inference_client.config import Settings


@pytest.fixture(autouse=True)
def private_config_dir(tmp_path, monkeypatch):
    """Keep every test away from the real settings and recent-cases files."""
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config" / "settings.json")


@pytest.fixture(scope="session")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def mock_server():
    mock = MockMonaiLabel()
    mock.start()
    yield mock
    mock.stop()


@pytest.fixture
def settings(mock_server, tmp_path):
    return Settings(
        server_url=mock_server.url,
        model="deepedit_seg",
        results_dir=str(tmp_path / "results"),
        studies_dir=str(tmp_path / "studies"),
    )


@pytest.fixture
def backend(settings):
    return MonaiLabelBackend(settings)
