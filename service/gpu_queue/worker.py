"""Takes one job at a time from the queue and runs it on the GPU server."""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from types import FrameType

import psycopg

from gpu_queue import config, db, gpu_client

log = logging.getLogger("gpu_queue.worker")


def write_result(job: db.Row, payload: bytes, extension: str) -> str:
    # The attempt number keeps a late worker from overwriting the file of the one that replaced it.
    name = f"job-{job['id']}-{job['attempts']}.{extension}"
    partial = config.RESULTS / f"{name}.part"
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    with partial.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, config.RESULTS / name)
    return name


def keep_lease(job: db.Row) -> None:
    try:
        with db.connect() as conn:
            if not db.renew(conn, job):
                log.warning("job %s: another worker owns it now", job["id"])
    except psycopg.OperationalError:
        log.warning("job %s: could not renew the lease, the database is not answering", job["id"])


def record(job: db.Row, result_file: str | None, error: str, retry: bool) -> None:
    """Save the outcome, waiting out a database restart so a finished scan is not lost."""
    while True:
        try:
            with db.connect() as conn:
                if result_file is not None:
                    status = db.complete(conn, job, result_file)
                else:
                    status = db.fail(conn, job, error, retry)
            break
        except psycopg.OperationalError:
            log.warning("job %s: the database is not answering, trying again", job["id"])
            time.sleep(config.POLL_EVERY)
    log.info("job %s: %s", job["id"], status or "another worker owns it now, so this outcome was dropped")


def run_job(pool: ThreadPoolExecutor, models: list[str], job: db.Row) -> None:
    log.info("job %s: attempt %s started", job["id"], job["attempts"])
    result_file, error, retry = None, "", False
    try:
        if job["model"] not in models:
            raise gpu_client.PermanentError(f"The GPU server does not have that model. It has: {', '.join(models)}.")
        # The scan blocks for minutes, so it gets the helper thread and this one keeps the lease alive.
        scan = pool.submit(gpu_client.run_scan, job["case_id"], job["model"])
        while not wait([scan], timeout=config.RENEW_EVERY).done:
            keep_lease(job)
        result_file = write_result(job, *scan.result())
    except gpu_client.TemporaryError as exc:
        error, retry = str(exc), True
    except gpu_client.PermanentError as exc:
        error = str(exc)
    except OSError as exc:
        error, retry = f"The result could not be saved ({exc.strerror}).", True
    except Exception as exc:
        # Only the type: the message could hold a case ID.
        error = "The worker hit a bug while running this scan."
        log.error("job %s: %s", job["id"], type(exc).__name__)
    record(job, result_file, error, retry)


def next_job(worker_id: str) -> tuple[db.Row, list[str]] | None:
    with db.connect() as conn:
        for row in db.recover(conn):
            log.warning("job %s: its worker went silent, now %s", row["id"], row["status"])
        if not db.work_is_waiting(conn):
            return None
        # Asking before claiming also means an outage of the GPU server uses up no attempts.
        models = gpu_client.idle_models()
        if models is None:
            log.info("Waiting for the GPU server. It is busy or down.")
            return None
        job = db.claim(conn, worker_id)
        return (job, models) if job else None


def run() -> None:
    stop = threading.Event()

    def ask_to_stop(signum: int, frame: FrameType | None) -> None:
        if stop.is_set():
            os._exit(1)  # Asked twice: leave like a crash, and the lease hands the job on.
        log.info("Stopping after the current scan. Ask again to stop now.")
        stop.set()

    signal.signal(signal.SIGINT, ask_to_stop)
    signal.signal(signal.SIGTERM, ask_to_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, ask_to_stop)

    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    log.info("Worker %s is ready.", worker_id)
    with ThreadPoolExecutor(max_workers=1) as pool:
        while not stop.is_set():
            found = None
            try:
                found = next_job(worker_id)
            except psycopg.OperationalError:
                log.warning("The database is not answering.")
            if found:
                job, models = found
                run_job(pool, models, job)
            else:
                stop.wait(config.POLL_EVERY)
