"""User-configurable settings, persisted to disk."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "unet-inference-client"
CONFIG_FILE = CONFIG_DIR / "settings.json"


@dataclass
class Settings:
    server_url: str = "http://127.0.0.1:8000"
    model: str = "deepedit_seg"
    results_dir: str = str(Path.home() / "segmentation-results")
    studies_dir: str = ""
    slicer_binary: str = ""
    model_dir: str = ""
    resolution: str = "192x192x224"
    skip_existing: bool = True
    server_python: str = ""
    server_app_dir: str = ""
    server_models: str = "deepedit"
    server_port: int = 8000
    gpu_index: str = "0"
    theme: str = "Dark"
    text_size: str = "Normal"

    @classmethod
    def load(cls) -> Settings:
        if not CONFIG_FILE.exists():
            return cls()
        try:
            return cls.from_json(CONFIG_FILE.read_text())
        except (OSError, ValueError):
            return cls()

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(self.to_json())

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> Settings:
        """Build settings from exported JSON; unknown keys are ignored, wrong types are an error."""
        try:
            stored = json.loads(text)
        except ValueError:
            raise ValueError("The file is not valid JSON.") from None
        if not isinstance(stored, dict):
            raise ValueError("The file does not contain a settings object.")
        fields = cls.__dataclass_fields__
        values = {}
        for key, value in stored.items():
            if key not in fields:
                continue
            expected = type(getattr(cls, key))
            if not isinstance(value, expected) or isinstance(value, bool) and expected is not bool:
                raise ValueError(f"'{key}' should be a {expected.__name__}, not {type(value).__name__}.")
            values[key] = value
        return cls(**values)

    def export_to(self, path: Path) -> None:
        path.write_text(self.to_json())

    @classmethod
    def import_from(cls, path: Path) -> Settings:
        try:
            text = path.read_text()
        except OSError as exc:
            raise ValueError(f"Could not read {path.name}: {exc.strerror or exc}.") from None
        return cls.from_json(text)

    def update_from(self, other: Settings) -> None:
        for key in self.__dataclass_fields__:
            setattr(self, key, getattr(other, key))

    def results_path(self) -> Path:
        return Path(self.results_dir).expanduser()

    def studies_path(self) -> Path | None:
        return Path(self.studies_dir).expanduser() if self.studies_dir else None

    def slicer_path(self) -> Path | None:
        return Path(self.slicer_binary).expanduser() if self.slicer_binary else None

    def model_path(self) -> Path | None:
        return Path(self.model_dir).expanduser() if self.model_dir else None

    def server_python_path(self) -> Path | None:
        return Path(self.server_python).expanduser() if self.server_python else None

    def server_app_path(self) -> Path | None:
        return Path(self.server_app_dir).expanduser() if self.server_app_dir else None

    def train_stats_path(self) -> Path | None:
        model_dir = self.model_path()
        if model_dir is None:
            return None
        matches = sorted(model_dir.glob("*/train_stats.json"))
        return matches[0] if matches else None

    def model_weights_path(self) -> Path | None:
        model_dir = self.model_path()
        if model_dir is None:
            return None
        weights = sorted(model_dir.glob("*.pt"))
        return weights[0] if weights else None
