"""gpu-queue: run the queue (init-db, issue-token, worker) or use it (submit, list, cancel, fetch)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg
import requests

from gpu_queue import db, worker
from gpu_queue.api import hash_token


def issue_token(name: str) -> None:
    """Add a user, or replace their token. Only the hash is stored, so this is the one time it is shown."""
    token = secrets.token_urlsafe(32)
    with db.connect() as conn:
        conn.execute(
            """INSERT INTO users (name, token_hash) VALUES (%s, %s)
               ON CONFLICT (name) DO UPDATE SET token_hash = EXCLUDED.token_hash""",
            (name, hash_token(token)),
        )
    print(f"Token for {name}. Copy it now, it can't be shown again. Any older one has stopped working.",
          file=sys.stderr)
    print(token)


def call(method: str, path: str, **kwargs: Any) -> requests.Response:
    """One request to the queue's API. Any failure is raised as a sentence for the user."""
    # From the environment and not a flag, because flags end up in the shell history.
    token = os.environ.get("GPU_QUEUE_TOKEN")
    if not token:
        raise RuntimeError("GPU_QUEUE_TOKEN is not set. Ask whoever runs the queue for a token.")
    url = os.environ.get("GPU_QUEUE_URL", "http://127.0.0.1:8090").rstrip("/")
    try:
        response = requests.request(method, url + path, headers={"Authorization": f"Bearer {token}"}, timeout=60,
                                    **kwargs)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the queue at {url} ({type(exc).__name__}). Check GPU_QUEUE_URL.") from None
    if not response.ok:
        try:
            message = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            message = f"{url} answered with HTTP {response.status_code}. Check that GPU_QUEUE_URL is the queue."
        raise RuntimeError(message)
    return response


def fetch(job_id: int, results: Path) -> None:
    """Save a finished scan as a result folder that the desktop client's Results and Compare tabs can read."""
    job = call("GET", f"/jobs/{job_id}").json()
    prediction = call("GET", f"/jobs/{job_id}/result").content
    extension = "nrrd" if prediction[:4] == b"NRRD" else "nii"
    elapsed = datetime.fromisoformat(job["finished_at"]) - datetime.fromisoformat(job["started_at"])
    folder = results / f"{job['case_id']}_{job['model']}_queue{job['id']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"pred.{extension}").write_bytes(prediction)
    (folder / "manifest.json").write_text(json.dumps({
        "case_id": job["case_id"], "model": job["model"], "prediction_format": extension,
        "elapsed_seconds": round(elapsed.total_seconds(), 1), "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "queue_job": job["id"],
    }, indent=2))
    print(f"Saved to {folder}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpu-queue", description="Share one GPU server between several people.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db", help="create the tables")
    commands.add_parser("issue-token", help="add a user, or replace a user's token").add_argument("name")
    commands.add_parser("worker", help="run queued scans until stopped")

    submit = commands.add_parser("submit", help="queue one or more scans")
    submit.add_argument("cases", nargs="+", metavar="case")
    submit.add_argument("--model", default="deepedit_seg")
    commands.add_parser("list", help="show your 50 newest jobs")
    commands.add_parser("cancel", help="cancel a job").add_argument("job_id", type=int)
    get = commands.add_parser("fetch", help="save a finished scan where the desktop client looks for results")
    get.add_argument("job_id", type=int)
    get.add_argument("--results", type=Path, default=Path.home() / "segmentation-results",
                     help="the desktop client's results folder (default: %(default)s)")
    return parser


def run(args: argparse.Namespace) -> None:
    if args.command == "init-db":
        with db.connect() as conn:
            db.init(conn)
    elif args.command == "issue-token":
        issue_token(args.name)
    elif args.command == "worker":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        worker.run()
    elif args.command == "submit":
        for case_id in args.cases:
            job = call("POST", "/jobs", json={"case_id": case_id, "model": args.model}).json()
            print(f"Job {job['id']} queued: {case_id}")
    elif args.command == "list":
        for job in call("GET", "/jobs").json()["jobs"]:
            print(f"{job['id']:>5}  {job['status']:<9}  {job['case_id']}  {job['error'] or ''}".rstrip())
    elif args.command == "cancel":
        job = call("POST", f"/jobs/{args.job_id}/cancel").json()
        when = "cancelled" if job["status"] == "cancelled" else "will be cancelled when its scan ends"
        print(f"Job {args.job_id} {when}.")
    elif args.command == "fetch":
        fetch(args.job_id, args.results)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except RuntimeError as exc:
        sys.exit(str(exc))
    except psycopg.OperationalError:
        sys.exit("The database is not answering. Check GPU_QUEUE_DB and that Postgres is running.")
