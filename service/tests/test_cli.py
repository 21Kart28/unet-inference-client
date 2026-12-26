"""The commands a lab user types, against a real API server on a free port."""

from __future__ import annotations

import json
import threading

import pytest
import uvicorn
from conftest import wait_for
from gpu_queue import api, cli, config, db


@pytest.fixture
def queue(database, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "server")
    server = uvicorn.Server(uvicorn.Config(api.app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    wait_for(lambda: server.started, "the API to start")
    port = server.servers[0].sockets[0].getsockname()[1]
    cli.main(["issue-token", "ana"])
    monkeypatch.setenv("GPU_QUEUE_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("GPU_QUEUE_TOKEN", capsys.readouterr().out.strip())

    def run(*args):
        cli.main([str(arg) for arg in args])
        return capsys.readouterr().out

    yield run
    server.should_exit = True
    thread.join(10)


def test_submit_list_cancel(queue, conn):
    assert queue("submit", "CASE_001", "CASE_002").splitlines() == ["Job 1 queued: CASE_001", "Job 2 queued: CASE_002"]
    db.claim(conn, "w1")
    assert queue("cancel", 1) == "Job 1 will be cancelled when its scan ends.\n"
    assert queue("cancel", 2) == "Job 2 cancelled.\n"
    assert [line.split()[:3] for line in queue("list").splitlines()] == [
        ["2", "cancelled", "CASE_002"], ["1", "running", "CASE_001"]]


def test_fetch_saves_a_result_folder_for_the_desktop_client(queue, conn, tmp_path):
    queue("submit", "CASE_001")
    job = db.claim(conn, "w1")
    config.RESULTS.mkdir()
    (config.RESULTS / "job-1-1.nrrd").write_bytes(b"NRRD...")
    db.complete(conn, job, "job-1-1.nrrd")
    queue("fetch", 1, "--results", tmp_path / "client")
    folder = tmp_path / "client" / "CASE_001_deepedit_seg_queue1"
    assert (folder / "pred.nrrd").read_bytes() == b"NRRD..."
    manifest = json.loads((folder / "manifest.json").read_text())
    assert (manifest["case_id"], manifest["model"], manifest["queue_job"]) == ("CASE_001", "deepedit_seg", 1)


def test_failures_are_one_sentence(queue, monkeypatch):
    with pytest.raises(SystemExit, match="You have no job 9."):
        queue("cancel", 9)
    monkeypatch.setenv("GPU_QUEUE_URL", "http://127.0.0.1:1")
    with pytest.raises(SystemExit, match="Could not reach the queue"):
        queue("list")
    monkeypatch.delenv("GPU_QUEUE_TOKEN")
    with pytest.raises(SystemExit, match="GPU_QUEUE_TOKEN is not set"):
        queue("list")


def test_a_missing_or_dead_database_is_explained(monkeypatch):
    monkeypatch.setattr(config, "DATABASE", "")
    with pytest.raises(SystemExit, match="GPU_QUEUE_DB is not set"):
        cli.main(["init-db"])
    monkeypatch.setattr(config, "DATABASE", "host=127.0.0.1 port=1")
    with pytest.raises(SystemExit, match="database is not answering"):
        cli.main(["init-db"])
