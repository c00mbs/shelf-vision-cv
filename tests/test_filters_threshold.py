import pytest
from shelf_vision.filters import blur, convolve, sharpen, sobel, IDENTITY_3X3
from shelf_vision.threshold import binarize, histogram, otsu_threshold


def test_identity_convolution():
    grid = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert convolve(grid, IDENTITY_3X3) == [[float(v) for v in r] for r in grid]


def test_blur_of_constant_is_constant():
    grid = [[100] * 5 for _ in range(5)]
    assert all(abs(v - 100) < 1e-9 for row in blur(grid) for v in row)


def test_sharpen_amplifies_centre():
    grid = [[0] * 3, [0, 100, 0], [0] * 3]
    assert sharpen(grid)[1][1] == 500.0


def test_sobel_vertical_edge():
    grid = [[0, 0, 255]] * 3
    mag, _ang = sobel(grid)
    assert mag[1][1] > 500
    flat_mag, _ = sobel([[50] * 3 for _ in range(3)])
    assert flat_mag[1][1] == 0.0


def test_even_kernel_rejected():
    with pytest.raises(ValueError):
        convolve([[1, 2], [3, 4]], [[1, 0], [0, 1]])


def test_otsu_bimodal():
    grid = [[20] * 10 + [220] * 10 for _ in range(10)]
    t = otsu_threshold(grid)
    assert 20 <= t < 220
    binary = binarize(grid, t)
    assert sum(sum(r) for r in binary) == 100


def test_otsu_constant_image():
    assert otsu_threshold([[77] * 4 for _ in range(4)]) == 77


def test_histogram_counts():
    assert histogram([[0, 255], [255, 0]])[255] == 2
    with pytest.raises(ValueError):
        histogram([[300]])
