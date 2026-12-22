import pytest
from shelf_vision.image import Image, parse_netpbm, read_image, write_image


def test_p5_binary_roundtrip(tmp_path):
    img = Image(3, 2, 255, 1, [[0, 128, 255], [10, 20, 30]])
    p = tmp_path / "a.pgm"
    write_image(img, p, binary=True)
    back = read_image(p)
    assert back.pixels == img.pixels and back.maxval == 255


def test_p2_ascii_with_comments():
    data = b"P2\n# a comment\n3 1\n255\n0 127 255\n"
    img = parse_netpbm(data)
    assert img.pixels == [[0, 127, 255]]


def test_p6_colour_and_gray_conversion(tmp_path):
    img = Image(2, 1, 255, 3, [[(255, 0, 0), (0, 0, 255)]])
    p = tmp_path / "c.ppm"
    write_image(img, p, binary=True)
    back = read_image(p)
    assert back.pixels == img.pixels
    gray = back.to_gray()
    assert gray.channels == 1
    assert gray.pixels[0][0] == 76   # 299*255//1000
    assert gray.pixels[0][1] == 29   # 114*255//1000


def test_p3_ascii_colour():
    img = parse_netpbm(b"P3 1 1 100 100 50 0")
    assert img.pixels == [[(100, 50, 0)]] and img.maxval == 100
    assert img.scaled_to_255().pixels == [[(255, 128, 0)]]


def test_16bit_binary():
    img = parse_netpbm(b"P5\n2 1\n65535\n" + (65535).to_bytes(2, "big") + (0).to_bytes(2, "big"))
    assert img.pixels == [[65535, 0]]


def test_rejects_garbage_and_truncation():
    with pytest.raises(ValueError):
        parse_netpbm(b"P9 1 1 255 0")
    with pytest.raises(ValueError):
        parse_netpbm(b"P5\n4 4\n255\n\x01\x02")
    with pytest.raises(ValueError):
        parse_netpbm(b"P2 2 2 10 0 1 2 99")  # sample > maxval
    with pytest.raises(ValueError):
        Image(2, 2, 255, 1, [[0, 0]])
