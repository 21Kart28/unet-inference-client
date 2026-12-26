"""Real worker processes against the fake GPU server, including one that is killed mid-scan."""

from __future__ import annotations

import signal
import sys

import psycopg
import pytest
from conftest import wait_for
from gpu_queue import config, db, worker
from mock_server import NRRD_HEADER, PREDICTION

STOP = signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGTERM


@pytest.fixture
def ended(get):
    def wait_until_ended(job_id):
        def check():
            row = get(job_id)
            return row if row["finished_at"] else None
        return wait_for(check, f"job {job_id} to end")
    return wait_until_ended


# one GPU


def test_two_workers_never_run_two_scans_at_once(gpu, start_worker, add_job, ended):
    gpu.delay = 0.15
    jobs = [add_job(user) for user in ("ana", "ben", "ana", "ben")]
    start_worker()
    start_worker()
    assert [ended(job_id)["status"] for job_id in jobs] == ["succeeded"] * 4
    assert len(gpu.infer_calls) == 4
    assert gpu.most_active == 1


# crash recovery


def test_another_worker_finishes_the_scan_of_a_killed_one(gpu, start_worker, add_job, get, ended):
    gpu.gate.clear()
    job_id = add_job()
    first = start_worker()
    wait_for(lambda: gpu.active == 1, "the first worker to reach the GPU")
    first.kill()
    held = get(job_id)
    assert held["status"] == "running"
    assert held["worker_id"].endswith(f":{first.pid}")

    second = start_worker()
    gpu.gate.set()
    row = ended(job_id)
    assert (row["status"], row["attempts"]) == ("succeeded", 2)
    assert row["worker_id"].endswith(f":{second.pid}")
    assert (config.RESULTS / row["result_file"]).read_bytes() == PREDICTION


def test_the_next_scan_waits_for_a_dead_workers_scan_to_leave_the_gpu(gpu, start_worker, add_job, get, ended):
    gpu.gate.clear()
    job_id = add_job()
    first = start_worker()
    wait_for(lambda: gpu.active == 1, "the first worker to reach the GPU")
    first.kill()
    second = start_worker()
    # The job is free again, but the server is still busy with the scan nobody is waiting for.
    wait_for(lambda: get(job_id)["status"] == "queued", "the job to be recovered")
    wait_for(lambda: second.log().count("busy or down") >= 2, "the second worker to find the GPU busy")
    assert len(gpu.infer_calls) == 1
    gpu.gate.set()
    assert ended(job_id)["status"] == "succeeded"
    assert gpu.most_active == 1


def test_a_scan_longer_than_its_lease_is_not_handed_over(conn, gpu, start_worker, add_job, ended):
    gpu.gate.clear()
    job_id = add_job()
    start_worker()
    wait_for(lambda: gpu.active == 1, "the worker to reach the GPU")
    start_worker()
    wait_for(lambda: conn.execute("SELECT now() > started_at + interval '2.5 s' AS past FROM jobs").fetchone()["past"],
             "the first lease to run out twice over")
    gpu.gate.set()
    assert ended(job_id)["attempts"] == 1


def test_a_late_worker_leaves_the_new_result_alone(conn, database, add_job, get, expire, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    job_id = add_job()
    late = db.claim(conn, "w1")
    expire(job_id)
    db.recover(conn)
    current = db.claim(conn, "w2")
    worker.record(current, worker.write_result(current, PREDICTION, "nrrd"), "", False)
    worker.record(late, worker.write_result(late, NRRD_HEADER.encode() + bytes(64), "nrrd"), "", False)
    assert (tmp_path / get(job_id)["result_file"]).read_bytes() == PREDICTION


def test_a_finished_scan_is_saved_after_a_database_outage(conn, database, add_job, get, expire, monkeypatch):
    monkeypatch.setattr(config, "POLL_EVERY", 0.01)
    job_id = add_job()
    job = db.claim(conn, "w1")
    expire(job_id)  # The outage outlasts the lease, but nobody has taken the job over.
    real_connect, failures = db.connect, iter([True, True])

    def connect():
        if next(failures, False):
            raise psycopg.OperationalError
        return real_connect()

    monkeypatch.setattr(db, "connect", connect)
    worker.record(job, "job-1-1.nrrd", "", False)
    assert get(job_id)["status"] == "succeeded"


# retries


def test_a_temporary_failure_is_tried_again(gpu, start_worker, add_job, ended):
    gpu.script.extend([500, 503])
    job_id = add_job()
    start_worker()
    row = ended(job_id)
    assert (row["status"], row["attempts"], row["error"]) == ("succeeded", 3, None)


def test_retries_stop_at_the_limit(gpu, start_worker, add_job, ended):
    gpu.script.extend([500] * 5)
    job_id = add_job()
    start_worker()
    row = ended(job_id)
    assert (row["status"], len(gpu.infer_calls)) == ("failed", 3)
    assert row["error"] == "The GPU server reported an error (HTTP 500)."


@pytest.mark.parametrize("answer, error", [(403, "refused"), (b"{}", "not an NRRD"), (b"\x1f\x8bbroken", "damaged")])
def test_a_permanent_failure_is_not_tried_again(gpu, start_worker, add_job, ended, answer, error):
    gpu.script.append(answer)
    job_id = add_job()
    start_worker()
    row = ended(job_id)
    assert (row["status"], len(gpu.infer_calls)) == ("failed", 1)
    assert error in row["error"]


def test_a_misspelled_case_or_model_never_reaches_the_gpu(gpu, start_worker, add_job, ended):
    wrong_case, wrong_model = add_job(case="PATIENT_X"), add_job(model="nope")
    start_worker()
    assert "no scan with that case ID" in ended(wrong_case)["error"]
    assert "It has: deepedit_seg." in ended(wrong_model)["error"]
    assert gpu.infer_calls == []


def test_a_scan_past_the_time_limit_fails_and_frees_the_queue(gpu, start_worker, add_job, ended):
    gpu.gate.clear()
    slow, waiting = add_job(), add_job()
    start_worker(GPU_QUEUE_SCAN_SECONDS="0.3")
    assert "still running" in ended(slow)["error"]
    assert len(gpu.infer_calls) == 1
    gpu.gate.set()
    assert ended(waiting)["status"] == "succeeded"
    assert gpu.most_active == 1


def test_an_outage_of_the_gpu_server_uses_up_no_attempts(gpu, start_worker, add_job, get, ended):
    port = int(gpu.url.rsplit(":", 1)[1])
    gpu.stop()
    job_id = add_job()
    process = start_worker()
    wait_for(lambda: process.log().count("busy or down") >= 2, "the worker to notice")
    assert get(job_id)["attempts"] == 0
    gpu.start(port)
    assert ended(job_id)["attempts"] == 1


# stopping


def test_asking_a_worker_to_stop_lets_the_scan_finish(gpu, start_worker, add_job, get):
    gpu.gate.clear()
    first, second = add_job(), add_job()
    process = start_worker()
    wait_for(lambda: gpu.active == 1, "the worker to reach the GPU")
    process.send(STOP)
    wait_for(lambda: "Stopping after" in process.log(), "the worker to hear it")
    gpu.gate.set()
    assert process.wait() == 0
    assert (get(first)["status"], get(second)["status"]) == ("succeeded", "queued")


def test_logs_and_errors_never_hold_a_case_id(gpu, start_worker, add_job, ended):
    gpu.script.append(500)
    jobs = [add_job(), add_job(case="PATIENT_X")]
    process = start_worker()
    errors = [ended(job_id)["error"] for job_id in jobs]
    assert not any(case in process.log() + str(errors) for case in ("CASE_001", "PATIENT_X"))
