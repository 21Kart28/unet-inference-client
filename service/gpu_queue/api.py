"""The HTTP API: submit, list, cancel and download. Every user has a token and sees only their own jobs."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator
from datetime import datetime
from typing import Annotated, Literal

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import AfterValidator, BaseModel, ConfigDict

from gpu_queue import config, db

LARGEST_ID = 2**63 - 1  # Postgres bigint. A larger number would be a database error, not a 404.
Status = Literal["queued", "running", "succeeded", "failed", "cancelled"]


def check_name(value: str) -> str:
    # MONAI Label opens an image name that exists as a path on the GPU server, so slashes must never
    # get through. These are the characters the desktop client's DICOM import produces.
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("use 1 to 128 letters, digits, dots, dashes or underscores, starting with a letter,"
                         " digit or underscore")
    return value


Name = Annotated[str, AfterValidator(check_name)]


class NewJob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: Name
    model: Name


class Job(BaseModel):
    """What a user sees. The worker, lease and file name stay internal."""

    id: int
    case_id: str
    model: str
    status: Status
    cancel_requested: bool
    attempts: int
    max_attempts: int
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class JobPage(BaseModel):
    jobs: list[Job]
    next_before: int | None


app = FastAPI(title="GPU job queue")


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0]
    message = first["msg"].removeprefix("Value error, ")
    return JSONResponse({"detail": f"{first['loc'][-1]}: {message}."}, status_code=422)


@app.exception_handler(psycopg.OperationalError)
def database_down(request: Request, exc: psycopg.OperationalError) -> JSONResponse:
    return JSONResponse({"detail": "The database is not answering. Try again in a minute."}, status_code=503)


def connection() -> Iterator[db.Connection]:
    with db.connect() as conn:
        yield conn


Conn = Annotated[db.Connection, Depends(connection)]
Bearer = Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]


def hash_token(token: str) -> str:
    # A plain hash is enough: the token is 256 random bits, so there is nothing to guess.
    return hashlib.sha256(token.encode()).hexdigest()


def current_user(conn: Conn, bearer: Bearer) -> int:
    row = None
    if bearer is not None:
        row = conn.execute("SELECT id FROM users WHERE token_hash = %s", (hash_token(bearer.credentials),)).fetchone()
    if row is None:
        raise HTTPException(401, "Missing or unknown token. Ask whoever runs the queue for a new one.",
                            headers={"WWW-Authenticate": "Bearer"})
    return int(row["id"])


User = Annotated[int, Depends(current_user)]


def own_job(conn: Conn, user_id: User, job_id: Annotated[int, Path(ge=1, le=LARGEST_ID)]) -> db.Row:
    row = conn.execute("SELECT * FROM jobs WHERE id = %s AND user_id = %s", (job_id, user_id)).fetchone()
    if row is None:
        # The same answer for someone else's job as for one that doesn't exist.
        raise HTTPException(404, f"You have no job {job_id}.")
    return row


OwnJob = Annotated[db.Row, Depends(own_job)]


@app.post("/jobs", status_code=201, response_model=Job)
def submit(new: NewJob, conn: Conn, user_id: User, response: Response) -> db.Row | None:
    row = conn.execute("INSERT INTO jobs (user_id, case_id, model) VALUES (%s, %s, %s) RETURNING *",
                       (user_id, new.case_id, new.model)).fetchone()
    assert row is not None
    response.headers["Location"] = f"/jobs/{row['id']}"
    return row


@app.get("/jobs")
def list_jobs(conn: Conn, user_id: User, status: Status | None = None,
              limit: Annotated[int, Query(ge=1, le=100)] = 50,
              before: Annotated[int, Query(ge=1, le=LARGEST_ID)] = LARGEST_ID) -> JobPage:
    """Newest first. Pass next_before as before to get the next page."""
    rows = conn.execute(
        """SELECT * FROM jobs WHERE user_id = %s AND id < %s AND (%s::text IS NULL OR status = %s)
           ORDER BY id DESC LIMIT %s""",
        (user_id, before, status, status, limit + 1),
    ).fetchall()
    more = len(rows) > limit
    return JobPage(jobs=[Job(**row) for row in rows[:limit]], next_before=rows[limit - 1]["id"] if more else None)


@app.get("/jobs/{job_id}", response_model=Job)
def get_job(job: OwnJob) -> db.Row:
    return job


@app.post("/jobs/{job_id}/cancel", response_model=Job)
def cancel(job: OwnJob, conn: Conn) -> db.Row:
    """A queued job is cancelled now, a running one when its scan ends."""
    row = db.cancel(conn, job["id"])
    if row is None:
        raise HTTPException(409, f"Job {job['id']} has already ended, so it can't be cancelled.")
    return row


@app.get("/jobs/{job_id}/result")
def result(job: OwnJob) -> FileResponse:
    if job["status"] != "succeeded":
        raise HTTPException(409, f"Job {job['id']} is {job['status']}, so it has no result to download.")
    gone = HTTPException(404, f"The result file for job {job['id']} is gone. Submit the scan again.")
    folder = os.path.realpath(config.RESULTS)
    path = os.path.realpath(os.path.join(folder, job["result_file"]))
    # The worker picks this name, not the user. Checked anyway, so a bad row can't hand out another file.
    if not path.startswith(folder + os.sep):
        raise gone
    if not os.path.isfile(path):
        raise gone
    return FileResponse(path, media_type="application/octet-stream",
                        filename=f"job-{job['id']}{os.path.splitext(path)[1]}")


@app.get("/health")
def health(conn: Conn) -> dict[str, str]:
    conn.execute("SELECT 1")
    return {"status": "ok"}
