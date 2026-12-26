import pytest
import requests
from mock_server import MockMonaiLabel


def test_head_tells_known_cases_from_unknown_ones(mock_server):
    url = f"{mock_server.url}/datastore/image"
    assert requests.head(url, params={"image": "CASE_001"}, timeout=5).status_code == 200
    assert requests.head(url, params={"image": "NOPE"}, timeout=5).status_code == 404


def test_a_test_can_script_the_answer_to_a_scan(backend, mock_server, monkeypatch):
    monkeypatch.setattr(mock_server, "infer", lambda model, image: (503, b""))
    with pytest.raises(requests.HTTPError, match="503"):
        backend.run_inference("CASE_001")


def test_delay_is_off_unless_asked_for():
    assert MockMonaiLabel().delay == 0
