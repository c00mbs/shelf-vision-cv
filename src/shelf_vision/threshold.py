"""Otsu thresholding implemented from the histogram definition."""
from __future__ import annotations


def histogram(grid, maxval=255):
    hist = [0] * (maxval + 1)
    for row in grid:
        for v in row:
            iv = int(round(v))
            if not (0 <= iv <= maxval):
                raise ValueError(f"value {v} outside 0..{maxval}")
            hist[iv] += 1
    return hist


def otsu_threshold(grid, maxval=255) -> int:
    """Threshold t maximising between-class variance (foreground = > t).

    Ties resolve to the smallest t (documented, deterministic).
    A constant image returns its sole value (no split exists).
    """
    hist = histogram(grid, maxval)
    total = sum(hist)
    if total == 0:
        raise ValueError("empty grid")
    sum_all = sum(i * c for i, c in enumerate(hist))
    w0 = 0
    sum0 = 0
    best_t, best_var = 0, -1.0
    for t in range(maxval):
        w0 += hist[t]
        sum0 += t * hist[t]
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        mu0 = sum0 / w0
        mu1 = (sum_all - sum0) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2  # proportional to between-class var
        if between > best_var:
            best_var, best_t = between, t
    if best_var < 0:  # constant image
        return next(i for i, c in enumerate(hist) if c)
    return best_t


def binarize(grid, threshold, foreground='bright'):
    if foreground == 'bright':
        return [[1 if v > threshold else 0 for v in row] for row in grid]
    if foreground == 'dark':
        return [[1 if v <= threshold else 0 for v in row] for row in grid]
    raise ValueError("foreground must be 'bright' or 'dark'")
