"""Template matching by normalized cross-correlation (NCC), from scratch.

NCC is invariant to affine brightness change a*patch+b (a>0), which is
why it suits shelf labels under uneven lighting better than raw SSD.
Brute force O(W*H*tw*th): honest, small-image only (see README limits).
"""
from __future__ import annotations
import math
from .components import Box


def ncc_at(grid, template, x0, y0) -> float:
    th, tw = len(template), len(template[0])
    n = tw * th
    t_mean = sum(sum(r) for r in template) / n
    p_sum = 0.0
    for y in range(th):
        p_sum += sum(grid[y0 + y][x0:x0 + tw])
    p_mean = p_sum / n
    num = t_ss = p_ss = 0.0
    for y in range(th):
        for x in range(tw):
            td = template[y][x] - t_mean
            pd = grid[y0 + y][x0 + x] - p_mean
            num += td * pd
            t_ss += td * td
            p_ss += pd * pd
    denom = math.sqrt(t_ss * p_ss)
    if denom == 0:
        return 0.0  # flat template or flat patch: correlation undefined -> 0
    return num / denom


def match_template(grid, template):
    """Return (best_score, best_box, score_map)."""
    h, w = len(grid), len(grid[0])
    th, tw = len(template), len(template[0])
    if tw > w or th > h:
        raise ValueError("template larger than image")
    scores = []
    best, best_xy = -2.0, (0, 0)
    for y in range(h - th + 1):
        row = []
        for x in range(w - tw + 1):
            s = ncc_at(grid, template, x, y)
            row.append(s)
            if s > best:
                best, best_xy = s, (x, y)
        scores.append(row)
    x, y = best_xy
    return best, Box(x, y, x + tw, y + th), scores


def find_matches(grid, template, threshold=0.9, min_distance=None):
    """Greedy non-maximum suppression over the NCC score map."""
    _best, _box, scores = match_template(grid, template)
    th, tw = len(template), len(template[0])
    if min_distance is None:
        min_distance = max(tw, th) // 2
    candidates = [(scores[y][x], x, y)
                  for y in range(len(scores)) for x in range(len(scores[0]))
                  if scores[y][x] >= threshold]
    candidates.sort(reverse=True)
    kept = []
    for score, x, y in candidates:
        if all(abs(x - kx) > min_distance or abs(y - ky) > min_distance
               for _s, kx, ky in kept):
            kept.append((score, x, y))
    return [(s, Box(x, y, x + tw, y + th)) for s, x, y in kept]
