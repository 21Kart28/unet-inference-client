"""The queue's SQL against a real Postgres, including the races between two workers."""

from __future__ import annotations

import threading

import psycopg
import pytest
from conftest import wait_for
from gpu_queue import db


def run_while_blocked(conn, blocker, statement):
    """Run statement(other connection) while blocker holds uncommitted work, then commit the blocker."""
    result = []
    with db.connect() as other:
        thread = threading.Thread(target=lambda: result.append(statement(other)))
        thread.start()
        # Without this the test could pass with no race happening at all.
        wait_for(lambda: conn.execute("SELECT cardinality(pg_blocking_pids(%s)) AS n",
                                      (other.info.backend_pid,)).fetchone()["n"], "the second worker to block")
        blocker.commit()
        thread.join(10)
    return result[0]


# one job per GPU


def test_a_gpu_runs_one_job_at_a_time_and_a_second_gpu_gets_the_next(conn, add_job):
    first, second = add_job(), add_job()
    assert db.claim(conn, "w1")["id"] == first
    assert not db.work_is_waiting(conn)
    assert db.claim(conn, "w2") is None
    assert db.claim(conn, "w3", gpu="gpu1")["id"] == second


def test_two_workers_claiming_at_once_start_one_job(conn, add_job, get):
    first, second = add_job(), add_job()
    with db.connect() as blocker:
        blocker.autocommit = False
        assert db.claim(blocker, "w1")["id"] == first
        assert run_while_blocked(conn, blocker, lambda other: db.claim(other, "w2")) is None
    assert get(first)["worker_id"] == "w1"
    assert (get(second)["status"], get(second)["attempts"]) == ("queued", 0)


def test_the_database_refuses_a_running_job_without_a_gpu(conn, add_job):
    # A unique index ignores NULLs, so this row would dodge the one-per-GPU rule.
    add_job()
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE jobs SET status = 'running', attempts = 1, worker_id = 'w1', started_at = now(),"
                     " lease_expires_at = now()")


def test_claim_passes_over_a_job_another_transaction_holds(conn, add_job):
    first, second = add_job(), add_job("ben")
    with db.connect() as other, other.transaction():
        other.execute("SELECT 1 FROM jobs WHERE id = %s FOR UPDATE", (first,))
        conn.execute("SET lock_timeout = '2s'")
        assert db.claim(conn, "w1")["id"] == second


# taking turns


def test_users_take_turns(conn, add_job):
    ana = [add_job("ana") for _ in range(3)]
    ben = add_job("ben")
    order = []
    while job := db.claim(conn, "w1"):
        order.append(job["id"])
        db.complete(conn, job, "x.nrrd")
    assert order == [ana[0], ben, ana[1], ana[2]]


# retries


def test_a_failed_scan_waits_longer_before_each_retry(conn, add_job, get):
    job_id = add_job()
    waits = []
    for _ in range(2):
        conn.execute("UPDATE jobs SET run_after = now()")
        assert db.fail(conn, db.claim(conn, "w1"), "The GPU server reported an error.", retry=True) == "queued"
        assert db.claim(conn, "w1") is None
        waits.append(round((get(job_id)["run_after"] - get(job_id)["started_at"]).total_seconds()))
    assert waits == [10, 20]


def test_retries_stop_at_the_limit(conn, add_job, get):
    job_id = add_job(max_attempts=1)
    assert db.fail(conn, db.claim(conn, "w1"), "The GPU server reported an error.", retry=True) == "failed"
    assert get(job_id)["finished_at"] is not None


def test_a_permanent_failure_is_final(conn, add_job):
    add_job()
    assert db.fail(conn, db.claim(conn, "w1"), "No such model.", retry=False) == "failed"


# crash recovery


def test_a_silent_workers_job_goes_back_in_the_queue(conn, add_job, expire):
    job_id = add_job()
    db.claim(conn, "w1")
    assert db.recover(conn) == []
    expire(job_id)
    assert db.recover(conn) == [{"id": job_id, "status": "queued"}]
    assert db.claim(conn, "w2")["attempts"] == 2


def test_a_worker_that_lost_its_job_cannot_change_it(conn, add_job, get, expire):
    job_id = add_job()
    late = db.claim(conn, "w1")
    expire(job_id)
    db.recover(conn)
    current = db.claim(conn, "w2")
    assert not db.renew(conn, late)
    assert db.complete(conn, late, "late.nrrd") is None
    assert db.fail(conn, late, "late", retry=False) is None
    assert get(job_id)["status"] == "running"
    assert db.complete(conn, current, "good.nrrd") == "succeeded"
    assert get(job_id)["result_file"] == "good.nrrd"


def test_a_renewed_job_is_not_recovered(conn, add_job, expire):
    job_id = add_job()
    job = db.claim(conn, "w1")
    expire(job_id)
    with db.connect() as blocker:
        blocker.autocommit = False
        assert db.renew(blocker, job)
        assert run_while_blocked(conn, blocker, db.recover) == []


def test_two_workers_recovering_at_once_recover_a_job_once(conn, add_job, expire):
    job_id = add_job()
    db.claim(conn, "w1")
    expire(job_id)
    with db.connect() as blocker:
        blocker.autocommit = False
        assert len(db.recover(blocker)) == 1
        assert run_while_blocked(conn, blocker, db.recover) == []


def test_a_scan_that_keeps_killing_its_worker_stops_at_the_limit(conn, add_job, get, expire):
    job_id = add_job(max_attempts=2)
    for _ in range(2):
        assert db.claim(conn, "w1")
        expire(job_id)
        db.recover(conn)
    assert get(job_id)["status"] == "failed"
    assert "stopped responding" in get(job_id)["error"]


# cancelling


def test_a_queued_job_is_cancelled_at_once(conn, add_job):
    job_id = add_job()
    assert db.cancel(conn, job_id)["status"] == "cancelled"
    assert db.claim(conn, "w1") is None
    assert db.cancel(conn, job_id) is None


def test_cancelling_a_running_scan_keeps_the_gpu_taken_until_it_ends(conn, add_job, get):
    first, second = add_job(), add_job()
    job = db.claim(conn, "w1")
    assert db.cancel(conn, first)["status"] == "running"
    assert db.claim(conn, "w2") is None
    assert db.complete(conn, job, "x.nrrd") == "cancelled"
    assert get(first)["result_file"] is None
    assert db.claim(conn, "w2")["id"] == second


@pytest.mark.parametrize("end", [
    lambda conn, job: db.fail(conn, job, "The GPU server reported an error.", retry=True),
    lambda conn, job: db.recover(conn)[0]["status"],
], ids=["failed", "crashed"])
def test_a_cancelled_scan_is_not_retried(conn, add_job, expire, end):
    job_id = add_job()
    job = db.claim(conn, "w1")
    db.cancel(conn, job_id)
    expire(job_id)
    assert end(conn, job) == "cancelled"
