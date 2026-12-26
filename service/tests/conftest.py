from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid

import psycopg
import pytest
from fake_gpu import FakeGpu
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
    raise AssertionError(f"Gave up after {seconds:g} s waiting for {what}.")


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


@pytest.fixture
def gpu():
    fake = FakeGpu()
    fake.start()
    yield fake
    fake.gate.set()
    fake.stop()


class Worker:
    """A real worker process. Its log goes to a file, because a full pipe would block it."""

    # A Windows venv's python.exe is a launcher, so the worker has to report its own pid.
    CODE = "import os; print(os.getpid(), flush=True); from gpu_queue.cli import main; main(['worker'])"

    def __init__(self, env, log_path):
        self._log_path = log_path
        # Its own process group, so a test can send Ctrl+Break to it and not to pytest.
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {}
        with log_path.open("wb") as log:
            self._process = subprocess.Popen([sys.executable, "-c", self.CODE], env=env, stdout=subprocess.PIPE,
                                             stderr=log, text=True, **flags)
        self.pid = int(self._process.stdout.readline())

    def log(self) -> str:
        return self._log_path.read_text(encoding="utf-8")

    def send(self, signum) -> None:
        self._process.send_signal(signum)

    def wait(self) -> int:
        return self._process.wait(20)

    def kill(self) -> None:
        # TerminateProcess on Windows, SIGKILL elsewhere: no handler or finally block gets to run.
        self._process.kill()
        self._process.wait(10)
        # The end of its output proves the worker itself is gone, not only the launcher.
        if not self._process.stdout.closed:
            self._process.stdout.read()
            self._process.stdout.close()


@pytest.fixture
def start_worker(database, gpu, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    workers = []

    def start(**extra):
        env = {**os.environ, "GPU_QUEUE_DB": database, "GPU_SERVER_URL": gpu.url,
               "GPU_QUEUE_RESULTS": str(config.RESULTS), "GPU_QUEUE_LEASE_SECONDS": "1.2",
               "GPU_QUEUE_POLL_SECONDS": "0.05", "GPU_QUEUE_RETRY_SECONDS": "0.05",
               "GPU_QUEUE_IDLE_SECONDS": "0.3", **extra}
        workers.append(Worker(env, tmp_path / f"worker{len(workers)}.log"))
        return workers[-1]

    yield start
    for started in workers:
        started.kill()
