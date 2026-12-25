import pytest
from PySide6.QtCore import QDeadlineTimer, QEventLoop
from PySide6.QtWidgets import QApplication

from unet_inference_client import app as app_module
from unet_inference_client import config, shortcuts, theme
from unet_inference_client.app import MainWindow, describe_snapshot, server_problem_hint
from unet_inference_client.backend import ServerSnapshot
from unet_inference_client.shortcuts_dialog import ShortcutsDialog


@pytest.fixture
def window(qt_app, settings):
    window = MainWindow(settings)
    yield window
    window.close()


def wait_until(condition, timeout_ms=5000):
    deadline = QDeadlineTimer(timeout_ms)
    while not condition():
        if deadline.hasExpired():
            raise TimeoutError("condition not met")
        QApplication.processEvents(QEventLoop.AllEvents, 50)


def test_refresh_runs_off_the_main_thread_and_loads_cases(window):
    assert window.status_label.text() == f"Server: {app_module.CHECKING}"
    assert not window.refresh_button.isEnabled()
    assert not window.run_button.isEnabled()
    assert window.run_button.toolTip() == "Checking the server..."

    wait_until(lambda: window.status_thread is None)

    assert window.status_label.text() == "Server: running on cuda:0"
    assert window.model_label.text() == "Checkpoint epoch 150, Dice 0.9123  \u00b7  3 cases, 2 with labels"
    assert window.case_box.count() == 3
    assert window.case_box.itemText(1) == "CASE_002  (no ground truth)"
    assert window.batch_list.count() == 3
    assert window.run_button.isEnabled()
    assert window.refresh_button.isEnabled()


def test_refresh_reports_unreachable_server(window, mock_server):
    wait_until(lambda: window.status_thread is None)
    mock_server.stop()
    window.refresh()
    wait_until(lambda: window.status_thread is None)

    assert window.status_label.text().startswith("Server: unreachable")
    assert window.model_label.text() == ""
    assert window.case_box.count() == 0
    assert not window.run_button.isEnabled()
    assert window.run_button.toolTip().startswith("Server unreachable")


def test_refresh_ignores_a_second_click_while_checking(window):
    first = window.status_thread
    window.refresh()
    assert window.status_thread is first
    wait_until(lambda: window.status_thread is None)


def test_describe_snapshot_without_training_stats():
    snapshot = ServerSnapshot(True, "running on cpu", [], total_images=5, labeled_images=1)
    assert describe_snapshot(snapshot) == "No training stats  \u00b7  5 cases, 1 with labels"
    assert describe_snapshot(ServerSnapshot(False, "unreachable (x)", [])) == ""


def test_server_problem_hint_while_checking():
    assert server_problem_hint(app_module.CHECKING) == "Checking the server..."


def test_first_run_opens_on_the_setup_tab(qt_app, settings):
    window = MainWindow(settings, first_run=True)
    try:
        assert window.tabs.tabText(window.tabs.currentIndex()) == "Setup"
        wait_until(lambda: window.setup_tab.worker_thread is None and window.status_thread is None)
        names = [check.name for check in window.setup_tab.checks]
        assert names == ["MONAI Label server", "Inference model", "3D Slicer", "Results folder", "Studies folder"]
        assert window.setup_tab.grid.count() == 15
        assert window.setup_tab.headline.text() == "Fix the red items before running inference."
        assert "Setup check: fix Studies folder." in window.log.toPlainText()
    finally:
        window.close()


def test_later_runs_open_on_the_run_tab(window):
    assert window.tabs.tabText(window.tabs.currentIndex()) == "Run"
    wait_until(lambda: window.setup_tab.worker_thread is None and window.status_thread is None)


def test_batch_runs_checked_cases_and_skips_them_next_time(window):
    wait_until(lambda: window.status_thread is None)
    window._set_all_checked(True)
    window.start_batch()
    assert not window.batch_run_button.isEnabled()
    wait_until(lambda: not window.inference_busy)

    log = window.log.toPlainText()
    assert "Finished in" in log and "3 completed, 0 skipped, 0 failed" in log
    assert window.results_table.rowCount() == 3
    assert not window.batch_resume_button.isEnabled()

    window.start_batch()
    wait_until(lambda: not window.inference_busy)
    assert "0 completed, 3 skipped, 0 failed" in window.log.toPlainText()


def test_results_hint_shows_until_a_case_has_run(window):
    assert window.results_view.showing_hint
    assert window.results_view.hint_label.text() == "No results yet. Run a case on the Run tab."
    wait_until(lambda: window.status_thread is None)
    window._set_all_checked(True)
    window.start_batch()
    wait_until(lambda: not window.inference_busy)
    assert not window.results_view.showing_hint


def test_batch_hint_shows_when_the_studies_folder_has_no_cases(window, mock_server):
    wait_until(lambda: window.status_thread is None)
    assert not window.batch_view.showing_hint
    mock_server.cases.clear()
    window.refresh()
    wait_until(lambda: window.status_thread is None)
    assert window.batch_view.showing_hint
    assert window.batch_view.hint_label.text() == app_module.NO_CASES_HINT
    mock_server.stop()
    window.refresh()
    wait_until(lambda: window.status_thread is None)
    assert window.batch_view.hint_label.text() == app_module.NO_SERVER_HINT


def test_run_tab_lists_recent_cases_first(window):
    wait_until(lambda: window.status_thread is None)
    window._set_all_checked(True)
    window.start_batch()
    wait_until(lambda: not window.inference_busy)

    texts = [window.case_box.itemText(i) for i in range(window.case_box.count())]
    assert texts[:3] == ["CASE_003  (recent)", "CASE_002  (recent)", "CASE_001  (recent)"]
    assert texts[-1] == "CASE_003"
    assert window.case_box.count() == 7

    window.refresh()
    wait_until(lambda: window.status_thread is None)
    assert window.case_box.itemText(0) == "CASE_003  (recent)"


def test_import_settings_fills_the_form_and_saves(window, tmp_path, monkeypatch):
    wait_until(lambda: window.status_thread is None)
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config" / "settings.json")
    shared = tmp_path / "shared.json"
    shared.write_text(window.settings.to_json().replace('"192x192x224"', '"96x96x96"'))
    monkeypatch.setattr(app_module.QFileDialog, "getOpenFileName", lambda *args: (str(shared), ""))

    window.import_settings()

    assert window.resolution_edit.text() == "96x96x96"
    assert window.settings.resolution == "96x96x96"
    assert "Settings imported from" in window.log.toPlainText()
    assert (tmp_path / "config" / "settings.json").exists()


def test_import_settings_rejects_a_broken_file(window, tmp_path, monkeypatch):
    broken = tmp_path / "broken.json"
    broken.write_text("{oops")
    monkeypatch.setattr(app_module.QFileDialog, "getOpenFileName", lambda *args: (str(broken), ""))
    before = window.settings.resolution

    window.import_settings()

    assert window.settings.resolution == before
    assert "Could not import" in window.log.toPlainText()
    assert "The file is not valid JSON." in window.log.toPlainText()


def test_saving_text_size_and_theme_restyles_the_window_at_once(window, qt_app):
    wait_until(lambda: window.status_thread is None)
    window.text_size_box.setCurrentText("Larger")
    window.theme_box.setCurrentText("Light")
    window.save_settings()
    assert window.settings.text_size == "Larger"
    assert window.settings.theme == "Light"
    assert "font-size: 17px;" in qt_app.styleSheet()
    assert theme.LIGHT.background in qt_app.styleSheet()
    assert config.CONFIG_FILE.exists()
    theme.apply(qt_app, config.Settings())


def test_keyboard_shortcuts_are_bound(window):
    bound = {name: action.shortcut().toString() for name, action in window.actions_by_name.items()}
    assert bound["run"] == "Ctrl+R"
    assert bound["batch"] == "Ctrl+B"
    assert bound["cancel"] == "Ctrl+."
    assert bound["refresh"] == "F5"
    assert bound["help"] == "F1"
    assert [bound[f"tab{i}"] for i in range(1, 9)] == [f"Ctrl+{i}" for i in range(1, 9)]
    assert window.tabs.count() == 8
    assert set(window.actions()) >= set(window.actions_by_name.values())

    window.actions_by_name["tab8"].trigger()
    assert window.tabs.tabText(window.tabs.currentIndex()) == "Settings"

    wait_until(lambda: window.status_thread is None)
    assert window.run_button.toolTip() == "Ctrl+R"


def test_shortcuts_button_opens_the_help_dialog(window):
    window.shortcuts_button.click()
    (dialog,) = window.findChildren(ShortcutsDialog)
    assert dialog.isVisible()
    assert dialog.rows == shortcuts.table()
    dialog.close()


def test_version_flag_exits_before_creating_a_window(monkeypatch, capsys):
    monkeypatch.setattr(app_module.sys, "argv", ["unet-client", "--version"])
    app_module.main()
    assert capsys.readouterr().out.strip() == "unet-client 0.2.0"
