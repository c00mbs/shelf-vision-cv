"""Adaptive (local-mean) thresholding and binary morphology, from scratch.

Why this exists: the v0.1 evaluation showed a single global Otsu
threshold is the wrong tool under a brightness gradient (recall 0.8614
on synthetic gradient scenes, docs/EVAL_RESULTS.md). A local-mean
threshold follows slow lighting changes across the frame. The integral
image makes each window mean O(1), so the whole pass is O(W*H).

Morphological closing (dilate then erode) fills thin dark gaps inside a
product -- label bands, printed text -- that otherwise split one item
into several components. It is the classical remedy named in the v0.1
methodology for the clean-scene splitting failure.
"""
from __future__ import annotations


def integral_image(grid):
    """Summed-area table with a zero border: S[y+1][x+1] = sum of
    grid[0..y][0..x]. Window sums are then four lookups."""
    h, w = len(grid), len(grid[0])
    sat = [[0.0] * (w + 1) for _ in range(h + 1)]
    for y in range(h):
        row_sum = 0.0
        for x in range(w):
            row_sum += grid[y][x]
            sat[y + 1][x + 1] = sat[y][x + 1] + row_sum
    return sat


def _window_sum(sat, x0, y0, x1, y1):
    """Sum over [x0, x1) x [y0, y1), coordinates already clipped."""
    return sat[y1][x1] - sat[y0][x1] - sat[y1][x0] + sat[y0][x0]


def adaptive_threshold(grid, window=31, offset=10.0, foreground="bright"):
    """Binary image: 1 where pixel exceeds its local mean by `offset`
    (bright foreground) or falls below it by `offset` (dark).

    `window` is the side of the square neighbourhood (odd, >= 3); it
    should be larger than the features to keep and smaller than the
    lighting variation to reject. `offset` is in gray levels: larger
    means stricter (fewer, more confident foreground pixels).
    Border windows are clipped, not padded, so means stay honest.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be odd and >= 3")
    if foreground not in ("bright", "dark"):
        raise ValueError("foreground must be 'bright' or 'dark'")
    h, w = len(grid), len(grid[0])
    sat = integral_image(grid)
    r = window // 2
    out = []
    for y in range(h):
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        row = []
        for x in range(w):
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            mean = _window_sum(sat, x0, y0, x1, y1) / ((x1 - x0) * (y1 - y0))
            if foreground == "bright":
                row.append(1 if grid[y][x] > mean + offset else 0)
            else:
                row.append(1 if grid[y][x] < mean - offset else 0)
        out.append(row)
    return out


def dilate(binary, radius=1):
    """Binary dilation with a square structuring element."""
    if radius < 1:
        raise ValueError("radius must be >= 1")
    h, w = len(binary), len(binary[0])
    sat = integral_image(binary)
    out = []
    for y in range(h):
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        row = []
        for x in range(w):
            x0, x1 = max(0, x - radius), min(w, x + radius + 1)
            row.append(1 if _window_sum(sat, x0, y0, x1, y1) > 0 else 0)
        out.append(row)
    return out


def erode(binary, radius=1):
    """Binary erosion with a square structuring element. Border
    windows are clipped, so objects touching the frame edge are not
    eroded from outside the image."""
    if radius < 1:
        raise ValueError("radius must be >= 1")
    h, w = len(binary), len(binary[0])
    sat = integral_image(binary)
    out = []
    for y in range(h):
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        row = []
        for x in range(w):
            x0, x1 = max(0, x - radius), min(w, x + radius + 1)
            full = (x1 - x0) * (y1 - y0)
            row.append(1 if _window_sum(sat, x0, y0, x1, y1) == full else 0)
        out.append(row)
    return out


def closing(binary, radius=1):
    """Dilate then erode: fills gaps/holes up to ~2*radius px wide
    without growing object outlines overall."""
    return erode(dilate(binary, radius), radius)
