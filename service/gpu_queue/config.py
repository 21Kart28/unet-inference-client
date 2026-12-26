"""Settings, read from environment variables so the API and every worker can share one set."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path


def _seconds(name: str, default: float) -> float:
    return float(os.environ.get(f"GPU_QUEUE_{name}_SECONDS", default))


DATABASE = os.environ.get("GPU_QUEUE_DB", "")
GPU_SERVER = os.environ.get("GPU_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
RESULTS = Path(os.environ.get("GPU_QUEUE_RESULTS", "results"))

# How long a silent worker keeps its job. Longer means slower recovery after a crash; shorter
# risks taking a job from a worker that only stalled.
LEASE = timedelta(seconds=_seconds("LEASE", 60))
RENEW_EVERY = LEASE.total_seconds() / 6
POLL_EVERY = _seconds("POLL", 2)
# Wait before the first retry. Each later one doubles it.
RETRY_WAIT = timedelta(seconds=_seconds("RETRY", 10))
# The GPU server answers /info/ at once when idle and not at all during a scan.
IDLE_TIMEOUT = _seconds("IDLE", 5)
SCAN_TIMEOUT = _seconds("SCAN", 1800)
