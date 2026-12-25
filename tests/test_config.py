import json
import re

import pytest

from unet_inference_client.config import Settings


def test_json_round_trip(tmp_path):
    original = Settings(server_url="http://lab:8000", model="unet", skip_existing=False, server_port=9000,
                        text_size="Large", theme="Light")
    target = tmp_path / "settings.json"
    original.export_to(target)
    assert json.loads(target.read_text())["server_port"] == 9000
    assert json.loads(target.read_text())["text_size"] == "Large"
    assert json.loads(target.read_text())["theme"] == "Light"
    assert Settings.import_from(target) == original


def test_from_json_ignores_unknown_keys_and_keeps_defaults():
    loaded = Settings.from_json(json.dumps({"model": "unet", "colour": "blue"}))
    assert loaded.model == "unet"
    assert loaded.server_url == Settings().server_url
    assert loaded.text_size == "Normal"
    assert loaded.theme == "Dark"


@pytest.mark.parametrize("text, message", [
    ("{not json", "The file is not valid JSON."),
    ("[1, 2]", "The file does not contain a settings object."),
    ('{"server_port": "8000"}', "'server_port' should be a int, not str."),
    ('{"skip_existing": 1}', "'skip_existing' should be a bool, not int."),
])
def test_from_json_rejects_bad_files_with_a_plain_sentence(text, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        Settings.from_json(text)


def test_import_from_missing_file_says_so(tmp_path):
    with pytest.raises(ValueError, match="Could not read nope.json"):
        Settings.import_from(tmp_path / "nope.json")


def test_update_from_copies_every_field():
    target = Settings()
    target.update_from(Settings(model="unet", gpu_index="1"))
    assert target == Settings(model="unet", gpu_index="1")
