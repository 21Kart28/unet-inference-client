import json

import numpy as np
import pytest
import SimpleITK as sitk
from PySide6.QtCore import QDeadlineTimer, QEventLoop
from PySide6.QtWidgets import QApplication

from unet_inference_client import metrics, theme
from unet_inference_client.compare_tab import CompareTab, write_metrics
from unet_inference_client.history import StoredResult


@pytest.fixture
def tab(qt_app, settings):
    return CompareTab(settings, lambda text: None)


def test_label_error_clears_when_the_field_changes(tab):
    tab.label_edit.setText("abc")
    tab.compute()
    assert tab.message_label.text().startswith("Label value must be")
    assert tab.message_label.property("role") == theme.ROLE_ERROR

    tab.label_edit.setText("2")
    assert tab.message_label.text() == ""
    assert not tab.message_is_error


def test_missing_prediction_error_clears_when_a_path_is_typed(tab):
    tab.compute()
    assert tab.message_label.text() == "Choose a prediction file first."

    tab.prediction_edit.setText("C:/somewhere/pred.nrrd")
    assert tab.message_label.text() == ""


def test_per_class_breakdown_fills_the_class_table(tab, tmp_path):
    def write(name, values):
        array = np.zeros((6, 6, 6), dtype=np.uint8)
        for (z, y, x), value in values.items():
            array[z, y, x] = value
        path = tmp_path / f"{name}.nrrd"
        sitk.WriteImage(sitk.GetImageFromArray(array), str(path))
        return path

    pred = write("pred", {(1, 1, 1): 1, (2, 2, 2): 2})
    gt = write("gt", {(1, 1, 1): 1, (3, 3, 3): 2})
    tab.prediction_edit.setText(str(pred))
    tab.ground_truth_edit.setText(str(gt))
    tab.hd95_box.setChecked(False)
    tab.per_class_box.setChecked(True)
    tab.compute()

    deadline = QDeadlineTimer(5000)
    while tab.busy:
        assert not deadline.hasExpired(), "compare did not finish"
        QApplication.processEvents(QEventLoop.AllEvents, 50)

    assert tab.class_table.isVisibleTo(tab)
    assert tab.class_table.rowCount() == 2
    assert [tab.class_table.item(r, 0).text() for r in range(2)] == ["1", "2"]
    assert [tab.class_table.item(r, 1).text() for r in range(2)] == ["1.0000", "0.0000"]
    assert tab.value_labels[0][2].text() == "0.5000"


def test_hint_shows_until_a_result_has_saved_metrics(tab, tmp_path):
    folder = tmp_path / "CASE_001_unet"
    folder.mkdir()
    result = StoredResult("CASE_001", folder, folder / "pred.nrrd", "unet", "1", "?", "2026-01-01")
    tab.set_results([result])
    assert tab.table_view.showing_hint
    assert tab.table_view.hint_label.text().startswith("No metrics saved yet.")

    metrics.save_metrics(folder, metrics.MaskMetrics(0.9, 1.0, 1.0, 0.0, None), "gt.nrrd")
    tab.set_results([result])
    assert not tab.table_view.showing_hint
    assert tab.table.rowCount() == 1


def test_export_writes_json_or_csv_by_suffix(tmp_path):
    rows = [{"case_id": "CASE_001", "dice": 0.9, "label": None, "hd95_mm": 1.5}]
    write_metrics(tmp_path / "m.json", rows)
    write_metrics(tmp_path / "m.csv", rows)

    saved = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert saved == rows
    csv_lines = (tmp_path / "m.csv").read_text().splitlines()
    assert csv_lines[0].startswith("timestamp,case_id,")
    assert ",CASE_001," in csv_lines[1]
