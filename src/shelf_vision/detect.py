"""Detection pipeline: blur -> threshold -> components -> filtered boxes.

Threshold stage is pluggable (v0.2): ``method="otsu"`` is the original
global threshold; ``method="adaptive"`` uses a local-mean threshold
that follows brightness gradients, optionally followed by morphological
closing to heal label-band splits. Default stays "otsu" so v0.1
numbers reproduce exactly.

Plus greedy IoU matching for evaluation. Deliberately classical and
inspectable: every stage's output can be dumped and checked by eye.
"""
from __future__ import annotations
from .adaptive import adaptive_threshold, closing
from .components import Box, label_components
from .filters import gaussian_blur
from .threshold import binarize, otsu_threshold


def detect_products(grid, min_area=120, min_width=8, min_height=10,
                    max_area_fraction=0.5, blur=True, method="otsu",
                    adaptive_window=31, adaptive_offset=10.0,
                    close_radius=0, min_fill=0.55):
    """grid: grayscale rows 0..255. Returns (boxes, info dict).

    info includes foreground ``coverage`` (fraction of pixels the
    threshold called foreground, before box filtering) -- the signal
    the audit-flag decision rule uses on unlabelled real photos.
    """
    if method not in ("otsu", "adaptive"):
        raise ValueError("method must be 'otsu' or 'adaptive'")
    h, w = len(grid), len(grid[0])
    work = gaussian_blur(grid) if blur else [list(map(float, r)) for r in grid]
    if method == "otsu":
        t = otsu_threshold([[min(255, max(0, round(v))) for v in row]
                            for row in work])
        binary = binarize(work, t, foreground='bright')
    else:
        t = None
        binary = adaptive_threshold(work, window=adaptive_window,
                                    offset=adaptive_offset)
    if close_radius:
        binary = closing(binary, radius=close_radius)
    coverage = sum(sum(row) for row in binary) / (w * h)
    _labels, comps = label_components(binary, connectivity=4)
    boxes = []
    for c in comps:
        if c.area < min_area:
            continue
        if c.box.width < min_width or c.box.height < min_height:
            continue
        if c.area > max_area_fraction * w * h:
            continue
        # fill ratio: shelf products are solid rectangles; noise blobs are not
        if c.area / c.box.area < min_fill:
            continue
        boxes.append(c.box)
    boxes.sort(key=lambda b: (b.y_min, b.x_min))
    return boxes, {"method": method, "otsu_threshold": t,
                   "components": len(comps), "kept": len(boxes),
                   "coverage": coverage}


def match_boxes(predicted, ground_truth, iou_threshold=0.5):
    """Greedy one-to-one matching by descending IoU.

    Returns dict with tp/fp/fn, precision, recall, mean matched IoU,
    and the matched (pred_idx, gt_idx, iou) triples.
    """
    pairs = []
    for pi, p in enumerate(predicted):
        for gi, g in enumerate(ground_truth):
            v = p.iou(g)
            if v >= iou_threshold:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for v, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi); used_g.add(gi)
        matches.append((pi, gi, v))
    tp = len(matches)
    fp = len(predicted) - tp
    fn = len(ground_truth) - tp
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else 1.0,
        "recall": tp / (tp + fn) if (tp + fn) else 1.0,
        "mean_iou": sum(m[2] for m in matches) / tp if tp else 0.0,
        "matches": matches,
    }
