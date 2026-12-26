from __future__ import annotations

import os
import time
import uuid

import psycopg
import pytest
from gpu_queue import config, db
from psycopg import sql
from psycopg.conninfo import make_conninfo

SERVER = os.environ.get("GPU_QUEUE_TEST_DB", "host=127.0.0.1 port=55433 user=postgres password=test dbname=postgres")
START_ONE = "docker run -d -p 127.0.0.1:55433:5432 -e POSTGRES_PASSWORD=test postgres:18"


def wait_for(check, what: str, seconds: float = 20.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.02)
    pytest.fail(f"Gave up after {seconds:g} s waiting for {what}.")


@pytest.fixture(scope="session")
def template():
    """An empty queue database that each test copies, so a leftover worker can't touch the next test's jobs."""
    try:
        root = psycopg.connect(SERVER, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError:
        # Never skip: a skipped suite looks like a passing one.
        pytest.exit(f"These tests need Postgres. Start one with:  {START_ONE}", returncode=1)
    name = f"queue_template_{uuid.uuid4().hex[:8]}"
    root.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    with psycopg.connect(make_conninfo(SERVER, dbname=name), autocommit=True) as conn:
        db.init(conn)
    yield root, name
    root.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
    root.close()


@pytest.fixture
def database(template, monkeypatch):
    root, source = template
    name = f"queue_test_{uuid.uuid4().hex[:8]}"
    root.execute(sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(sql.Identifier(name), sql.Identifier(source)))
    monkeypatch.setattr(config, "DATABASE", make_conninfo(SERVER, dbname=name))
    yield config.DATABASE
    root.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def conn(database):
    with db.connect() as conn:
        yield conn


@pytest.fixture
def add_job(conn):
    def add(user: str = "ana", case: str = "CASE_001", model: str = "deepedit_seg", max_attempts: int = 3) -> int:
        conn.execute("INSERT INTO users (name, token_hash) VALUES (%s, %s) ON CONFLICT DO NOTHING", (user, user))
        return conn.execute(
            """INSERT INTO jobs (user_id, case_id, model, max_attempts)
               VALUES ((SELECT id FROM users WHERE name = %s), %s, %s, %s) RETURNING id""",
            (user, case, model, max_attempts),
        ).fetchone()["id"]

    return add


@pytest.fixture
def get(conn):
    return lambda job_id: conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()


@pytest.fixture
def expire(conn):
    """Make a running job look like its worker went silent, without waiting for the lease to run out."""
    return lambda job_id: conn.execute("UPDATE jobs SET lease_expires_at = now() WHERE id = %s", (job_id,))
