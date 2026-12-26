"""gpu-queue: set up the queue and run a worker."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import psycopg

from gpu_queue import db, worker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpu-queue", description="Share one GPU server between several people.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db", help="create the tables")
    commands.add_parser("worker", help="run queued scans until stopped")
    return parser


def run(args: argparse.Namespace) -> None:
    if args.command == "init-db":
        with db.connect() as conn:
            db.init(conn)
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
