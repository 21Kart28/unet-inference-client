import json
import subprocess
import sys

import pytest
from mock_server import PREDICTION

from unet_inference_client import cli, config, history


@pytest.fixture
def run(mock_server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "missing.json")
    results = tmp_path / "results"
    studies = tmp_path / "studies"

    def invoke(*args):
        argv = ["--server", mock_server.url, "--results", str(results), "--studies", str(studies), *args]
        code = cli.main(argv)
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    invoke.results = results
    invoke.studies = studies
    return invoke


def test_status_lists_cases(run):
    code, out, err = run("status")
    assert code == 0 and err == ""
    assert "running on cuda:0" in out
    assert "checkpoint epoch 150, Dice 0.9123" in out
    assert "  CASE_002  (no ground truth)" in out


def test_status_json_is_parseable(run):
    code, out, err = run("status", "--json")
    assert code == 0 and err == ""
    parsed = json.loads(out)
    assert parsed["is_up"] is True and parsed["message"] == "running on cuda:0"
    assert parsed["epoch"] == "150" and parsed["dice"] == "0.9123"
    assert parsed["cases"][1] == {"case_id": "CASE_002", "has_ground_truth": False}


def test_status_json_reports_a_server_that_is_not_ready(run):
    code, out, err = run("--model", "nope", "status", "--json")
    assert code == 1
    assert json.loads(out)["is_up"] is False
    assert err.startswith("The server is not ready.")


def test_models_lists_what_the_server_serves(run, mock_server):
    mock_server.models = ["deepedit_seg", "aorta_unet"]
    code, out, err = run("models")
    assert code == 0 and err == ""
    assert out.splitlines() == [
        f"Server {mock_server.url}: 2 model(s)",
        "  aorta_unet  segmentation  aorta  cuda:0",
        "  deepedit_seg  segmentation  aorta  cuda:0",
    ]


def test_models_warns_when_the_configured_model_is_missing(run):
    code, out, err = run("--model", "nope", "models")
    assert code == 1
    assert "  deepedit_seg" in out
    assert err.startswith("'nope' is not served.")


def test_models_json_is_parseable(run):
    code, out, err = run("models", "--json")
    assert code == 0 and err == ""
    (model,) = json.loads(out)["models"]
    assert model == {"name": "deepedit_seg", "type": "segmentation", "labels": ["aorta"], "dimension": 3,
                     "description": "deepedit_seg on a DynUNet", "device": "cuda:0"}


def test_status_fails_when_model_is_not_loaded(run):
    code, out, err = run("--model", "nope", "status")
    assert code == 1
    assert "'nope' not loaded" in out
    assert err.startswith("The server is not ready.")


def test_status_fails_when_server_is_down(run, mock_server):
    mock_server.stop()
    code, _, err = run("status")
    assert code == 1
    assert err.startswith("The server is not ready.")


def test_batch_runs_listed_cases_and_skips_them_next_time(run, mock_server):
    code, out, _ = run("batch", "--cases", "CASE_001,CASE_003")
    assert code == 0
    assert "[1/2] CASE_001 done in" in out
    assert "2 completed, 0 skipped, 0 failed" in out
    assert [case for _, case in mock_server.infer_calls] == ["CASE_001", "CASE_003"]
    assert len(history.scan(run.results)) == 2

    code, out, _ = run("batch", "--all", "--skip-existing")
    assert code == 0
    assert "Skipped CASE_001: result already exists" in out
    assert "1 completed, 2 skipped, 0 failed" in out


def test_batch_reports_a_failed_case_with_nonzero_exit(run, mock_server):
    mock_server.infer_response = b"not an image"
    code, out, _ = run("batch", "--cases", "CASE_001")
    assert code == 1
    assert "CASE_001 failed: Server returned non-image data" in out
    assert "0 completed, 0 skipped, 1 failed" in out


def test_batch_stops_before_the_first_case_when_the_model_is_not_loaded(run, mock_server):
    code, out, err = run("--model", "nope", "batch", "--all")
    assert code == 1
    assert "'nope' not loaded" in out
    assert err.startswith("The server is not ready.")
    assert mock_server.infer_calls == []
    assert history.scan(run.results) == []


def test_batch_without_cases_is_a_usage_error(run):
    with pytest.raises(SystemExit) as exit_info:
        run("batch")
    assert exit_info.value.code == 2


def test_compare_saves_metrics_and_report_reads_them(run, tmp_path):
    run("batch", "--cases", "CASE_001,CASE_002")
    labels = run.studies / "labels" / "final"
    labels.mkdir(parents=True)
    (labels / "CASE_001.nrrd").write_bytes(PREDICTION)

    code, out, _ = run("compare")
    assert code == 0
    assert "CASE_001 (deepedit_seg): Dice 1.0000" in out
    assert "1 result(s) have no ground truth" in out
    (result,) = [r for r in history.scan(run.results) if r.case_id == "CASE_001"]
    saved = json.loads((result.output_dir / "metrics.json").read_text())
    assert saved["dice"] == 1.0 and saved["classes"][0]["label"] == 1

    target = tmp_path / "report.html"
    code, out, _ = run("report", "--format", "html", "-o", str(target))
    assert code == 0
    assert "written to" in out
    assert "<td>1.0000</td>" in target.read_text(encoding="utf-8")


def test_compare_needs_a_studies_folder(run, mock_server, tmp_path, monkeypatch, capsys):
    code = cli.main(["--server", mock_server.url, "--results", str(tmp_path), "compare"])
    assert code == 1
    assert capsys.readouterr().err.startswith("No studies folder.")


def test_report_without_metrics_says_what_to_do(run):
    code, _, err = run("report", "-o", str(run.results / "r.md"))
    assert code == 1
    assert err.startswith("No result has saved metrics.")


def test_version_flag_prints_the_installed_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == "unet-client-cli 0.2.1"


def test_cli_does_not_import_qt():
    probe = "import sys, unet_inference_client.cli; print('PySide6' in sys.modules)"
    completed = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "False"
