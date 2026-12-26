"""gpu-queue: set up the queue, hand out tokens and run a worker."""

from __future__ import annotations

import argparse
import logging
import secrets
import sys
from collections.abc import Sequence

import psycopg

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpu-queue", description="Share one GPU server between several people.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db", help="create the tables")
    commands.add_parser("issue-token", help="add a user, or replace a user's token").add_argument("name")
    commands.add_parser("worker", help="run queued scans until stopped")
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


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except RuntimeError as exc:
        sys.exit(str(exc))
    except psycopg.OperationalError:
        sys.exit("The database is not answering. Check GPU_QUEUE_DB and that Postgres is running.")
