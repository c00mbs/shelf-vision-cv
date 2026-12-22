import pytest
from shelf_vision.config import load_config, validate_config
from shelf_vision.detect import detect_products, match_boxes
from shelf_vision.synthetic import generate_scene


def test_scene_deterministic_and_labelled():
    a = generate_scene(seed=42, noise_sigma=5.0)
    b = generate_scene(seed=42, noise_sigma=5.0)
    assert a.image.pixels == b.image.pixels
    assert a.boxes == b.boxes and len(a.boxes) >= 6
    assert a.meta["synthetic"] is True
    c = generate_scene(seed=43, noise_sigma=5.0)
    assert c.image.pixels != a.image.pixels


def test_clean_scene_detection_is_strong():
    scene = generate_scene(seed=1, noise_sigma=0.0)
    boxes, info = detect_products(scene.image.pixels)
    result = match_boxes(boxes, scene.boxes, iou_threshold=0.5)
    assert result["precision"] >= 0.9
    assert result["recall"] >= 0.9
    assert result["mean_iou"] >= 0.8
    assert 35 < info["otsu_threshold"] < 200


def test_match_boxes_counts():
    from shelf_vision.components import Box
    gt = [Box(0, 0, 10, 10), Box(20, 20, 30, 30)]
    pred = [Box(0, 0, 10, 10), Box(50, 50, 60, 60)]
    r = match_boxes(pred, gt)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)
    assert r["precision"] == 0.5 and r["recall"] == 0.5


def test_occluders_and_salt_run():
    scene = generate_scene(seed=3, noise_sigma=10.0, salt_fraction=0.01, occluders=2)
    boxes, _info = detect_products(scene.image.pixels)
    assert isinstance(boxes, list)  # degraded input must not crash


def test_config_validation():
    assert validate_config({})["min_area"] == 120
    assert validate_config({"min_area": 50})["min_area"] == 50
    with pytest.raises(ValueError):
        validate_config({"nope": 1})
    with pytest.raises(ValueError):
        validate_config({"min_area": True})       # bool is not an int here
    with pytest.raises(ValueError):
        validate_config({"iou_threshold": 1.5})
    with pytest.raises(ValueError):
        validate_config({"blur": "yes"})
    assert load_config(None)["blur"] is True
