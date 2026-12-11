from unet_inference_client import recent


def test_load_without_a_file_is_empty():
    assert recent.load() == []


def test_remember_moves_to_the_front_and_trims():
    for index in range(12):
        recent.remember(f"CASE_{index:03d}")
    recent.remember("CASE_005")
    cases = recent.load()
    assert cases[:2] == ["CASE_005", "CASE_011"]
    assert len(cases) == recent.LIMIT
    assert "CASE_000" not in cases and "CASE_001" not in cases


def test_load_ignores_a_broken_file():
    recent.path().parent.mkdir(parents=True)
    recent.path().write_text("{oops")
    assert recent.load() == []
    recent.path().write_text("[1, \"CASE_001\"]")
    assert recent.load() == ["CASE_001"]
