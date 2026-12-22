"""v0.2: adaptive threshold, morphology, decision cost, real sample."""
import os

import pytest

from shelf_vision.adaptive import (adaptive_threshold, closing, dilate,
                                   erode, integral_image)
from shelf_vision.decision import (audit_flag, cost_sweep,
                                   expected_cost_per_image)
from shelf_vision.detect import detect_products, match_boxes
from shelf_vision.realdata import classify_failure, load_manifest, load_sample
from shelf_vision.synthetic import generate_scene
from shelf_vision.components import Box

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "real_sample")


def test_integral_image_window_sums():
    sat = integral_image([[1, 2], [3, 4]])
    assert sat[2][2] == 10
    assert sat[1][2] == 3
    assert sat[2][1] == 4


def test_adaptive_follows_gradient_where_global_fails():
    # Bright block on the dim (left) side of a strong gradient: a
    # global threshold set by the bright right side misses it.
    grid = [[40 + x for x in range(80)] for _ in range(40)]
    for y in range(10, 30):
        for x in range(5, 20):
            grid[y][x] += 60
    binary = adaptive_threshold(grid, window=21, offset=10.0)
    assert binary[20][12] == 1          # block centre found
    assert binary[20][70] == 0          # bright background not foreground


def test_adaptive_rejects_bad_window():
    with pytest.raises(ValueError):
        adaptive_threshold([[0] * 5] * 5, window=4)


def test_closing_fills_thin_gap():
    binary = [[1] * 10 for _ in range(10)]
    for y in range(10):
        binary[y][5] = 0                # 1px dark seam (label band)
    closed = closing(binary, radius=1)
    assert all(v == 1 for row in closed for v in row)


def test_dilate_erode_roundtrip_on_block():
    binary = [[0] * 9 for _ in range(9)]
    binary[4][4] = 1
    assert sum(sum(r) for r in dilate(binary, 1)) == 9
    assert sum(sum(r) for r in erode(dilate(binary, 1), 1)) == 1


def test_adaptive_closing_beats_otsu_under_gradient():
    # The measured v0.2 claim, as a regression test on 5 seeds.
    recalls = {}
    for name, kw in (("otsu", dict(method="otsu")),
                     ("adaptive+closing",
                      dict(method="adaptive", close_radius=1))):
        tp = fn = 0
        for seed in range(5):
            scene = generate_scene(seed=seed, noise_sigma=5.0,
                                   gradient=80.0)
            boxes, _ = detect_products(scene.image.pixels, **kw)
            r = match_boxes(boxes, scene.boxes)
            tp += r["tp"]; fn += r["fn"]
        recalls[name] = tp / (tp + fn)
    assert recalls["adaptive+closing"] > recalls["otsu"] + 0.05


def test_detect_rejects_unknown_method_and_reports_coverage():
    with pytest.raises(ValueError):
        detect_products([[0] * 20] * 20, method="magic")
    scene = generate_scene(seed=0, noise_sigma=5.0)
    _boxes, info = detect_products(scene.image.pixels, method="adaptive")
    assert 0.0 < info["coverage"] < 1.0


def test_decision_cost_and_sweep():
    assert expected_cost_per_image(90, 10, 5, 10, fp_cost=1, fn_cost=2) == 2.0
    sweep = cost_sweep({"a": (90, 10, 0, 10), "b": (80, 0, 20, 10)},
                       ratios=(1.0, 10.0))
    assert sweep[1.0]["best"] == "a"
    assert sweep[10.0]["best"] == "a"   # FN-heavy b never wins here
    with pytest.raises(ValueError):
        expected_cost_per_image(0, 0, 0, 0)


def test_audit_flag_rules():
    assert audit_flag([], 0.5) is True
    assert audit_flag([Box(0, 0, 5, 5)], 0.95) is True
    assert audit_flag([Box(0, 0, 5, 5)], 0.40) is False


def test_failure_taxonomy():
    assert classify_failure([], 96, 96) == "zero_boxes"
    assert classify_failure([Box(0, 0, 90, 90)], 96, 96) == "merged_mass"
    many = [Box(i, 0, i + 1, 2) for i in range(26)]
    assert classify_failure(many, 96, 96) == "fragmented"
    assert classify_failure([Box(0, 0, 20, 20)], 96, 96) == "plausible"


def test_real_sample_manifest_integrity():
    entries = load_manifest(SAMPLE)
    assert len(entries) == 81
    assert len({e["fine_class"] for e in entries}) == 81
    cats = {e["category"] for e in entries}
    assert cats == {"Fruit", "Vegetables", "Packages"}
    for e in entries:
        assert os.path.exists(os.path.join(SAMPLE, e["file"]))
        assert len(e["source_sha256"]) == 64


def test_real_sample_loads_and_detects():
    sample = list(load_sample(SAMPLE))
    assert len(sample) == 81
    entry, grid = sample[0]
    assert len(grid) == 96 and len(grid[0]) == 96
    boxes, info = detect_products(grid, min_area=58, method="adaptive")
    assert info["method"] == "adaptive"
    assert classify_failure(boxes, 96, 96) in (
        "zero_boxes", "merged_mass", "fragmented", "plausible")
