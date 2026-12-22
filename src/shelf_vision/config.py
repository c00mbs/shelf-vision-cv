"""Config loading with strict validation (unknown keys are errors)."""
from __future__ import annotations
import json

DEFAULTS = {
    "min_area": 120,
    "min_width": 8,
    "min_height": 10,
    "max_area_fraction": 0.5,
    "blur": True,
    "iou_threshold": 0.5,
    "template_threshold": 0.9,
}
_TYPES = {"min_area": int, "min_width": int, "min_height": int,
          "max_area_fraction": float, "blur": bool,
          "iou_threshold": float, "template_threshold": float}


def validate_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError("config must be a JSON object")
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    out = dict(DEFAULTS)
    for key, value in cfg.items():
        expected = _TYPES[key]
        # bool is a subclass of int: check it explicitly
        if expected is bool and not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean")
        if expected is int and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"{key} must be an integer")
        if expected is float and (isinstance(value, bool)
                                  or not isinstance(value, (int, float))):
            raise ValueError(f"{key} must be a number")
        out[key] = float(value) if expected is float else value
    if out["min_area"] < 1 or out["min_width"] < 1 or out["min_height"] < 1:
        raise ValueError("min_area/min_width/min_height must be >= 1")
    for key in ("max_area_fraction", "iou_threshold", "template_threshold"):
        if not (0.0 < out[key] <= 1.0):
            raise ValueError(f"{key} must be in (0, 1]")
    return out


def load_config(path=None) -> dict:
    if path is None:
        return dict(DEFAULTS)
    with open(path, encoding="utf-8") as fh:
        return validate_config(json.load(fh))
