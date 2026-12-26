from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from gpu_queue import api, cli, config, db

SCAN = {"case_id": "CASE_001", "model": "deepedit_seg"}


@pytest.fixture
def user(database, capsys):
    def sign_in(name):
        cli.main(["issue-token", name])
        token = capsys.readouterr().out.strip()
        return TestClient(api.app, headers={"Authorization": f"Bearer {token}"})
    return sign_in


def submit(client, **changes):
    response = client.post("/jobs", json={**SCAN, **changes})
    assert response.status_code == 201, response.text
    return response.json()["id"]


# who can see what


def test_a_missing_or_unknown_token_is_refused(database):
    client = TestClient(api.app)
    for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic x"}):
        response = client.post("/jobs", json=SCAN, headers=headers)
        assert (response.status_code, response.headers["www-authenticate"]) == (401, "Bearer")


def test_one_user_cannot_see_or_cancel_anothers_job(user, get):
    ana, ben = user("ana"), user("ben")
    job_id = submit(ana)
    assert ben.get("/jobs").json()["jobs"] == []
    for method, path in (("GET", ""), ("GET", "/result"), ("POST", "/cancel")):
        assert ben.request(method, f"/jobs/{job_id}{path}").status_code == 404
    assert get(job_id)["status"] == "queued"


def test_a_new_token_replaces_the_old_one(user):
    old, new = user("ana"), user("ana")
    assert (old.get("/jobs").status_code, new.get("/jobs").status_code) == (401, 200)


def test_only_the_hash_of_a_token_is_stored(user, conn):
    token = user("ana").headers["authorization"].removeprefix("Bearer ")
    stored = conn.execute("SELECT * FROM users").fetchone()
    assert token not in str(stored)
    assert stored["token_hash"] == api.hash_token(token)


# jobs


def test_a_job_goes_from_queued_to_a_downloaded_result(user, conn, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    ana = user("ana")
    created = ana.post("/jobs", json=SCAN)
    url = created.headers["location"]
    assert created.json()["status"] == "queued"
    assert ana.get(f"{url}/result").status_code == 409

    job = db.claim(conn, "w1")
    assert ana.get(url).json()["status"] == "running"
    (tmp_path / "job-1-1.nrrd").write_bytes(b"NRRD...")
    db.complete(conn, job, "job-1-1.nrrd")
    assert ana.get(url).json()["status"] == "succeeded"
    download = ana.get(f"{url}/result")
    assert download.content == b"NRRD..."
    assert SCAN["case_id"] not in download.headers["content-disposition"]


@pytest.mark.parametrize("name", ["../secret.nrrd", "missing.nrrd"])
def test_a_download_never_leaves_the_results_folder(user, conn, tmp_path, monkeypatch, name):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    config.RESULTS.mkdir()
    (tmp_path / "secret.nrrd").write_bytes(b"NRRD secret")
    ana = user("ana")
    job_id = submit(ana)
    db.complete(conn, db.claim(conn, "w1"), name)
    assert ana.get(f"/jobs/{job_id}/result").status_code == 404


def test_cancelling_queued_running_and_finished_jobs(user, conn):
    ana = user("ana")
    queued, running = submit(ana), submit(ana)
    assert ana.post(f"/jobs/{queued}/cancel").json()["status"] == "cancelled"
    assert db.claim(conn, "w1")["id"] == running
    answer = ana.post(f"/jobs/{running}/cancel").json()
    assert (answer["status"], answer["cancel_requested"]) == ("running", True)
    assert ana.post(f"/jobs/{queued}/cancel").status_code == 409


def test_jobs_are_listed_newest_first_in_pages(user):
    ana = user("ana")
    ids = [submit(ana) for _ in range(5)]
    seen, before = [], None
    while True:
        page = ana.get("/jobs", params={"limit": 2, **({"before": before} if before else {})}).json()
        seen += [job["id"] for job in page["jobs"]]
        before = page["next_before"]
        if before is None:
            break
    assert seen == ids[::-1]
    assert ana.get("/jobs", params={"status": "running"}).json()["jobs"] == []


# bad input


@pytest.mark.parametrize(
    "name", ["../x", "..", ".x", "-x", "a/b", "a\\b", "C:x", "", "a\n", "a b", "a?b", "é", "x" * 129])
def test_a_name_that_could_be_a_path_or_url_is_refused(user, name):
    response = user("ana").post("/jobs", json={**SCAN, "case_id": name})
    assert response.status_code == 422
    assert response.json()["detail"].startswith("case_id: use 1 to 128 letters")


@pytest.mark.parametrize("path", ["/jobs/0", "/jobs/" + "9" * 40, "/jobs/x", "/jobs?limit=0", "/jobs?status=lost"])
def test_bad_numbers_and_filters_are_refused(user, path):
    assert user("ana").get(path).status_code == 422


def test_a_database_outage_is_a_503_in_plain_words(user, monkeypatch):
    ana = user("ana")
    monkeypatch.setattr(config, "DATABASE", "host=127.0.0.1 port=1 connect_timeout=1")
    for path in ("/jobs", "/health"):
        response = ana.get(path)
        assert response.status_code == 503
        assert response.json()["detail"].startswith("The database is not answering.")
