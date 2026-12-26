"""The queue itself: every SQL statement that moves a job from one state to the next.

Connections are autocommit, so each statement is its own transaction. Times always come from the
database's now(), because the workers' clocks may disagree.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

import psycopg
from psycopg.rows import dict_row

from gpu_queue import config

Row = dict[str, Any]
Connection = psycopg.Connection[Row]


def connect() -> Connection:
    if not config.DATABASE:
        # libpq would quietly fall back to whatever Postgres listens on localhost:5432.
        raise RuntimeError("GPU_QUEUE_DB is not set. Example: host=localhost dbname=gpu_queue user=gpu_queue")
    return psycopg.connect(config.DATABASE, autocommit=True, row_factory=dict_row, connect_timeout=5)


def init(conn: Connection) -> None:
    conn.execute(files("gpu_queue").joinpath("schema.sql").read_bytes())


def work_is_waiting(conn: Connection, gpu: str = "gpu0") -> bool:
    row = conn.execute(
        """
        SELECT EXISTS (SELECT 1 FROM jobs WHERE status = 'queued' AND run_after <= now())
           AND NOT EXISTS (SELECT 1 FROM jobs WHERE status = 'running' AND gpu = %s) AS waiting
        """,
        (gpu,),
    ).fetchone()
    return row is not None and bool(row["waiting"])


def claim(conn: Connection, worker_id: str, gpu: str = "gpu0") -> Row | None:
    """Start the next job on this GPU, or return None when there is nothing to run or the GPU is taken.

    The user who was served longest ago goes next, so one person's 50 scans don't block another's one.
    """
    try:
        return conn.execute(
            """
            UPDATE jobs
            SET status = 'running', attempts = attempts + 1, gpu = %(gpu)s, worker_id = %(worker_id)s,
                started_at = now(), lease_expires_at = now() + %(lease)s
            WHERE id = (
                SELECT q.id
                FROM jobs q
                WHERE q.status = 'queued'
                  AND q.run_after <= now()
                  AND NOT EXISTS (SELECT 1 FROM jobs r WHERE r.status = 'running' AND r.gpu = %(gpu)s)
                ORDER BY (SELECT max(s.started_at) FROM jobs s WHERE s.user_id = q.user_id) NULLS FIRST, q.id
                LIMIT 1
                FOR UPDATE SKIP LOCKED
            )
            RETURNING id, case_id, model, attempts
            """,
            {"gpu": gpu, "worker_id": worker_id, "lease": config.LEASE},
        ).fetchone()
    except psycopg.errors.UniqueViolation:
        # Another worker took the GPU between our check and our update. Our job is still queued.
        return None


def renew(conn: Connection, job: Row) -> bool:
    """Keep a running job. False means another worker owns it now."""
    return conn.execute(
        "UPDATE jobs SET lease_expires_at = now() + %s WHERE id = %s AND status = 'running' AND attempts = %s",
        (config.LEASE, job["id"], job["attempts"]),
    ).rowcount == 1


def recover(conn: Connection) -> list[Row]:
    """Take back jobs whose worker went silent. Safe for several workers to run at once.

    This has to be its own statement: inside claim() the freed GPU would not be visible yet.
    """
    return conn.execute(
        """
        UPDATE jobs
        SET status = CASE WHEN cancel_requested THEN 'cancelled'
                          WHEN attempts < max_attempts THEN 'queued'
                          ELSE 'failed' END,
            finished_at = CASE WHEN attempts < max_attempts AND NOT cancel_requested THEN NULL ELSE now() END,
            error = 'The worker stopped responding while running this scan.'
        WHERE status = 'running' AND lease_expires_at <= now()
        RETURNING id, status
        """
    ).fetchall()


def complete(conn: Connection, job: Row, result_file: str) -> str | None:
    """Record a finished scan and return the job's new status, or None if another worker owns it now."""
    row = conn.execute(
        """
        UPDATE jobs
        SET status = CASE WHEN cancel_requested THEN 'cancelled' ELSE 'succeeded' END,
            result_file = CASE WHEN cancel_requested THEN NULL ELSE %s END,
            error = NULL, finished_at = now()
        WHERE id = %s AND status = 'running' AND attempts = %s
        RETURNING status
        """,
        (result_file, job["id"], job["attempts"]),
    ).fetchone()
    return row["status"] if row else None


def fail(conn: Connection, job: Row, error: str, retry: bool) -> str | None:
    """Record a failed scan. It goes back in the queue if a retry could help and attempts are left."""
    row = conn.execute(
        """
        UPDATE jobs
        SET status = CASE WHEN cancel_requested THEN 'cancelled'
                          WHEN %(retry)s AND attempts < max_attempts THEN 'queued'
                          ELSE 'failed' END,
            finished_at = CASE WHEN %(retry)s AND attempts < max_attempts AND NOT cancel_requested
                               THEN NULL ELSE now() END,
            run_after = now() + %(wait)s * 2 ^ (attempts - 1),
            error = %(error)s
        WHERE id = %(id)s AND status = 'running' AND attempts = %(attempts)s
        RETURNING status
        """,
        {"id": job["id"], "attempts": job["attempts"], "error": error, "retry": retry, "wait": config.RETRY_WAIT},
    ).fetchone()
    return row["status"] if row else None


def cancel(conn: Connection, job_id: int) -> Row | None:
    """Cancel a queued job now, or a running one when its scan ends. None means it already finished.

    The GPU server cannot stop a scan, so a running job keeps the GPU until then. Freeing it early
    would let a second scan start beside the first.
    """
    return conn.execute(
        """
        UPDATE jobs
        SET cancel_requested = true,
            status = CASE WHEN status = 'queued' THEN 'cancelled' ELSE status END,
            finished_at = CASE WHEN status = 'queued' THEN now() END
        WHERE id = %s AND status IN ('queued', 'running')
        RETURNING *
        """,
        (job_id,),
    ).fetchone()
