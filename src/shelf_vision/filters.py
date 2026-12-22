"""Convolution kernels on grayscale grids (list[list[float|int]]).

Border handling is explicit: 'clamp' (replicate edge, default),
'zero', or 'reflect'. No hidden padding choices.
"""
from __future__ import annotations
import math

BLUR_3X3 = [[1/9]*3 for _ in range(3)]
GAUSSIAN_3X3 = [[1/16, 2/16, 1/16], [2/16, 4/16, 2/16], [1/16, 2/16, 1/16]]
SHARPEN_3X3 = [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]
SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
IDENTITY_3X3 = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]


def _sample(grid, x, y, border):
    h, w = len(grid), len(grid[0])
    if 0 <= x < w and 0 <= y < h:
        return grid[y][x]
    if border == 'zero':
        return 0.0
    if border == 'clamp':
        return grid[min(max(y, 0), h - 1)][min(max(x, 0), w - 1)]
    if border == 'reflect':
        # reflect-101 style, single reflection is enough for 3x3/5x5 on sane sizes
        def refl(i, n):
            if n == 1:
                return 0
            while i < 0 or i >= n:
                i = -i if i < 0 else 2 * (n - 1) - i
            return i
        return grid[refl(y, h)][refl(x, w)]
    raise ValueError(f"unknown border mode {border!r}")


def convolve(grid, kernel, border='clamp'):
    if not grid or not grid[0]:
        raise ValueError("empty grid")
    kh, kw = len(kernel), len(kernel[0])
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel dimensions must be odd")
    if any(len(r) != kw for r in kernel):
        raise ValueError("kernel rows must have equal length")
    h, w = len(grid), len(grid[0])
    ry, rx = kh // 2, kw // 2
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            acc = 0.0
            for ky in range(kh):
                for kx in range(kw):
                    acc += kernel[ky][kx] * _sample(grid, x + kx - rx, y + ky - ry, border)
            row.append(acc)
        out.append(row)
    return out


def blur(grid, border='clamp'):
    return convolve(grid, BLUR_3X3, border)


def gaussian_blur(grid, border='clamp'):
    return convolve(grid, GAUSSIAN_3X3, border)


def sharpen(grid, border='clamp'):
    return convolve(grid, SHARPEN_3X3, border)


def sobel(grid, border='clamp'):
    """Return (magnitude, direction_radians) grids."""
    gx = convolve(grid, SOBEL_X, border)
    gy = convolve(grid, SOBEL_Y, border)
    mag, ang = [], []
    for y in range(len(grid)):
        mrow, arow = [], []
        for x in range(len(grid[0])):
            mrow.append(math.hypot(gx[y][x], gy[y][x]))
            arow.append(math.atan2(gy[y][x], gx[y][x]))
        mag.append(mrow); ang.append(arow)
    return mag, ang


def clamp_round(grid, lo=0, hi=255):
    return [[min(hi, max(lo, round(v))) for v in row] for row in grid]
