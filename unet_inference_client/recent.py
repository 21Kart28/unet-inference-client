"""The last few cases run, kept under the config folder so the Run tab can list them first."""

from __future__ import annotations

import json
from pathlib import Path

from unet_inference_client import config

FILE_NAME = "recent_cases.json"
LIMIT = 10


def path() -> Path:
    return config.CONFIG_DIR / FILE_NAME


def load() -> list[str]:
    try:
        stored = json.loads(path().read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(stored, list):
        return []
    return [case for case in stored if isinstance(case, str)][:LIMIT]


def remember(case_id: str) -> list[str]:
    """Move the case to the front of the list, drop the oldest past the limit, and save."""
    cases = [case_id] + [case for case in load() if case != case_id]
    cases = cases[:LIMIT]
    try:
        path().parent.mkdir(parents=True, exist_ok=True)
        path().write_text(json.dumps(cases))
    except OSError:
        pass
    return cases
