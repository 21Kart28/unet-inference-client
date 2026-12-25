from unet_inference_client import theme
from unet_inference_client.config import Settings


def test_stylesheet_scales_with_the_text_size():
    normal = theme.stylesheet(text_size="Normal")
    larger = theme.stylesheet(text_size="Larger")
    assert "font-size: 13px;" in normal
    assert "font-size: 17px;" in larger
    assert normal != larger


def test_unknown_text_size_falls_back_to_normal():
    assert theme.stylesheet(text_size="Huge") == theme.stylesheet(text_size="Normal")
    assert theme.stylesheet() == theme.stylesheet("Dark", "Normal")


def test_both_palettes_produce_a_stylesheet():
    dark = theme.stylesheet("Dark")
    light = theme.stylesheet("Light")
    assert theme.DARK.background in dark and theme.LIGHT.background not in dark
    assert theme.LIGHT.background in light and theme.DARK.background not in light
    for colour in (theme.LIGHT.green, theme.LIGHT.red, theme.LIGHT.amber, theme.LIGHT.text_dim):
        assert colour in light
    assert theme.stylesheet("Sepia") == dark


def test_apply_sets_the_active_palette(qt_app):
    theme.apply(qt_app, Settings(theme="Light", text_size="Large"))
    assert theme.active() is theme.LIGHT
    assert "font-size: 15px;" in qt_app.styleSheet()
    theme.apply(qt_app, Settings())
    assert theme.active() is theme.DARK
