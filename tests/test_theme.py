from unet_inference_client import theme


def test_stylesheet_scales_with_the_text_size():
    normal = theme.stylesheet("Normal")
    larger = theme.stylesheet("Larger")
    assert "font-size: 13px;" in normal
    assert "font-size: 17px;" in larger
    assert normal != larger
    assert theme.stylesheet("Large") == theme.stylesheet("Large")


def test_unknown_text_size_falls_back_to_normal():
    assert theme.stylesheet("Huge") == theme.stylesheet("Normal")
    assert theme.stylesheet() == theme.stylesheet("Normal")
