"""Headless command line for scripted runs: status, models, batch, compare and report without the window."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

import requests

from unet_inference_client import __version__, batch_plan, history, metrics, report
from unet_inference_client.backend import MonaiLabelBackend
from unet_inference_client.config import Settings


class CommandError(Exception):
    """A failure the user can act on; the message is printed as-is."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unet-client-cli",
        description="Run the U-Net inference client from a script. Settings come from the saved "
                    "config; the flags below override them for this run.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--server", help="MONAI Label server URL")
    parser.add_argument("--model", help="inference model name")
    parser.add_argument("--results", help="results folder")
    parser.add_argument("--studies", help="studies folder with labels/final ground truth")
    commands = parser.add_subparsers(dest="command", required=True)

    status = commands.add_parser("status", help="print the server state and the cases it knows")
    status.add_argument("--json", action="store_true", help="print a JSON object instead of text")

    models = commands.add_parser("models", help="list the models the server serves")
    models.add_argument("--json", action="store_true", help="print a JSON object instead of text")

    run = commands.add_parser("batch", help="run inference on cases")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--cases", help="comma-separated case IDs")
    which.add_argument("--all", action="store_true", help="every case on the server")
    run.add_argument("--skip-existing", action="store_true",
                     help="skip cases that already have a result from this model")

    compare = commands.add_parser("compare", help="Dice of stored results against ground truth")
    compare.add_argument("--label", type=int, help="compare one label value instead of the whole mask")

    rep = commands.add_parser("report", help="write a metrics report")
    rep.add_argument("--format", choices=("md", "html"), default="md")
    rep.add_argument("-o", "--output", required=True, help="file to write")
    return parser


def settings_from(args: argparse.Namespace) -> Settings:
    settings = Settings.load()
    if args.server:
        settings.server_url = args.server
    if args.model:
        settings.model = args.model
    if args.results:
        settings.results_dir = args.results
    if args.studies:
        settings.studies_dir = args.studies
    return settings


def _dump(payload: dict, out: TextIO) -> None:
    json.dump(payload, out, indent=2)
    print(file=out)


def cmd_status(settings: Settings, args: argparse.Namespace, out: TextIO) -> int:
    snapshot = MonaiLabelBackend(settings).snapshot()
    if args.json:
        _dump({
            "server": settings.server_url, "model": settings.model, "is_up": snapshot.is_up,
            "message": snapshot.message, "epoch": snapshot.epoch, "dice": snapshot.dice,
            "total_images": snapshot.total_images, "labeled_images": snapshot.labeled_images,
            "cases_error": snapshot.cases_error, "cases": [asdict(case) for case in snapshot.cases],
        }, out)
    else:
        print(f"Server {settings.server_url}: {snapshot.message}", file=out)
    if not snapshot.is_up:
        raise CommandError("The server is not ready. Check the URL and the model name.")
    if args.json:
        return 0
    print(f"Model {settings.model}, checkpoint epoch {snapshot.epoch}, Dice {snapshot.dice}", file=out)
    print(f"{snapshot.total_images} cases, {snapshot.labeled_images} with labels", file=out)
    if snapshot.cases_error:
        raise CommandError(f"Could not list cases: {snapshot.cases_error}")
    for case in snapshot.cases:
        print(f"  {case.case_id}" + ("" if case.has_ground_truth else "  (no ground truth)"), file=out)
    return 0


def cmd_models(settings: Settings, args: argparse.Namespace, out: TextIO) -> int:
    models = MonaiLabelBackend(settings).list_models()
    if args.json:
        _dump({"server": settings.server_url, "models": [asdict(model) for model in models]}, out)
        return 0
    print(f"Server {settings.server_url}: {len(models)} model(s)", file=out)
    for model in models:
        details = [part for part in (model.type, ", ".join(model.labels), model.device) if part]
        print(f"  {model.name}" + "".join(f"  {part}" for part in details), file=out)
    if settings.model not in {model.name for model in models}:
        raise CommandError(f"'{settings.model}' is not served. Pass --model with one of the names above.")
    return 0


def cmd_batch(settings: Settings, args: argparse.Namespace, out: TextIO) -> int:
    backend = MonaiLabelBackend(settings)
    is_up, message = backend.server_status()
    if not is_up:
        # Checked once here so a wrong model name is one message, not one failure per case.
        print(f"Server {settings.server_url}: {message}", file=out)
        raise CommandError("The server is not ready. Check the URL and the model name.")
    if args.all:
        try:
            cases = [case.case_id for case in backend.list_cases()]
        except (requests.RequestException, ValueError) as exc:
            raise CommandError(f"Could not list cases from {settings.server_url}: {exc}") from exc
    else:
        cases = [case.strip() for case in args.cases.split(",") if case.strip()]
    if not cases:
        raise CommandError("No cases to run.")

    done = batch_plan.completed_cases(history.scan(settings.results_path()), settings.model, settings.server_url)
    planned = batch_plan.plan(cases, done, args.skip_existing)
    for case_id in planned.skipped:
        print(f"Skipped {case_id}: result already exists", file=out)

    failed = 0
    total = len(planned.to_run)
    for index, case_id in enumerate(planned.to_run, start=1):
        print(f"[{index}/{total}] {case_id} ...", file=out, flush=True)
        try:
            result = backend.run_inference(case_id)
        except Exception as exc:
            failed += 1
            print(f"[{index}/{total}] {case_id} failed: {exc}", file=out)
            continue
        print(f"[{index}/{total}] {case_id} done in {result.elapsed_seconds:.1f} s -> {result.output_dir}", file=out)

    print(f"{total - failed} completed, {len(planned.skipped)} skipped, {failed} failed", file=out)
    return 1 if failed else 0


def cmd_compare(settings: Settings, args: argparse.Namespace, out: TextIO) -> int:
    studies = settings.studies_path()
    if studies is None:
        raise CommandError("No studies folder. Pass --studies or set it in the app's Settings tab.")
    results = history.scan(settings.results_path())
    if not results:
        raise CommandError(f"No results in {settings.results_path()}. Run a batch first.")

    compared = failed = skipped = 0
    for result in results:
        ground_truth = metrics.find_ground_truth(studies, result.case_id)
        if ground_truth is None:
            skipped += 1
            continue
        try:
            measured = metrics.compare(result.prediction_path, ground_truth, args.label)
            classes = metrics.compare_classes(result.prediction_path, ground_truth) if args.label is None else None
            metrics.save_metrics(result.output_dir, measured, ground_truth, args.label, classes)
        except (metrics.GeometryMismatch, FileNotFoundError, ValueError, OSError) as exc:
            failed += 1
            print(f"{result.case_id} ({result.model}): could not compare: {exc}", file=out)
            continue
        compared += 1
        print(f"{result.case_id} ({result.model}): Dice {measured.dice:.4f}", file=out)

    if skipped:
        print(f"{skipped} result(s) have no ground truth in {studies / 'labels' / 'final'}", file=out)
    if not compared and not failed:
        raise CommandError("Nothing compared. Name each label file after its case, like CASE_001.nrrd.")
    print(f"Compared {compared}, failed {failed}", file=out)
    return 1 if failed else 0


def cmd_report(settings: Settings, args: argparse.Namespace, out: TextIO) -> int:
    document = report.from_results(history.scan(settings.results_path()), settings.server_url, settings.model)
    if not document.tables[0].rows:
        raise CommandError(document.notes[0])
    text = report.to_html(document) if args.format == "html" else report.to_markdown(document)
    destination = Path(args.output)
    try:
        destination.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise CommandError(f"Could not write {destination}: {exc.strerror or exc}") from exc
    print(f"Report for {len(document.tables[0].rows)} result(s) written to {destination}", file=out)
    return 0


COMMANDS = {
    "status": cmd_status, "models": cmd_models, "batch": cmd_batch, "compare": cmd_compare, "report": cmd_report,
}


def main(argv: Sequence[str] | None = None, out: TextIO | None = None, err: TextIO | None = None) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](settings_from(args), args, out)
    except CommandError as exc:
        print(str(exc), file=err)
        return 1
    except requests.RequestException as exc:
        print(f"Could not reach the server: {type(exc).__name__}. Check the URL and that it is running.", file=err)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=err)
        return 130


if __name__ == "__main__":
    sys.exit(main())
