"""Which cases a batch should run, and which already have a result. No Qt here, so the CLI can use it."""

from __future__ import annotations

from dataclasses import dataclass, field

from unet_inference_client.history import StoredResult


@dataclass(frozen=True)
class BatchPlan:
    to_run: list[str]
    skipped: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BatchSummary:
    completed: int
    skipped: int
    failed: int
    cancelled: bool
    remaining: list[str]


def completed_cases(results: list[StoredResult], model: str, server: str) -> set[str]:
    """Cases with a stored prediction from this model on this server, whatever the checkpoint."""
    server = server.rstrip("/")
    return {r.case_id for r in results if r.model == model and r.server.rstrip("/") == server}


def plan(case_ids: list[str], done: set[str], skip_existing: bool) -> BatchPlan:
    if not skip_existing:
        return BatchPlan(list(case_ids))
    return BatchPlan(
        [case for case in case_ids if case not in done],
        [case for case in case_ids if case in done],
    )
