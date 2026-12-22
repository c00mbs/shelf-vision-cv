#!/usr/bin/env python3
"""Evaluation on SYNTHETIC shelf scenes only (seeded, labelled).

Conditions sweep noise / salt / occlusion / gradient. Metrics are
micro-averaged precision/recall at IoU>=0.5, mean matched IoU, and
wall-clock runtime per image. Writes eval/results.json and prints a
Markdown table. Deterministic scenes; only runtime varies run to run.
"""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shelf_vision.detect import detect_products, match_boxes  # noqa: E402
from shelf_vision.synthetic import generate_scene  # noqa: E402

CONDITIONS = [
    {"name": "clean", "noise_sigma": 0.0},
    {"name": "noise_sigma_5", "noise_sigma": 5.0},
    {"name": "noise_sigma_15", "noise_sigma": 15.0},
    {"name": "noise_sigma_30", "noise_sigma": 30.0},
    {"name": "salt_1pct", "noise_sigma": 5.0, "salt_fraction": 0.01},
    {"name": "occluders_2", "noise_sigma": 5.0, "occluders": 2},
    {"name": "gradient_80", "noise_sigma": 5.0, "gradient": 80.0},
]
SEEDS = list(range(20))


def run():
    rows = []
    for cond in CONDITIONS:
        kwargs = {k: v for k, v in cond.items() if k != "name"}
        tp = fp = fn = 0
        ious, times_ms = [], []
        for seed in SEEDS:
            scene = generate_scene(seed=seed, **kwargs)
            start = time.perf_counter()
            boxes, _info = detect_products(scene.image.pixels)
            times_ms.append((time.perf_counter() - start) * 1000)
            r = match_boxes(boxes, scene.boxes, iou_threshold=0.5)
            tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
            ious.extend(m[2] for m in r["matches"])
        rows.append({
            "condition": cond["name"], "images": len(SEEDS),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else 1.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 1.0,
            "mean_matched_iou": round(statistics.mean(ious), 4) if ious else 0.0,
            "runtime_ms_per_image_mean": round(statistics.mean(times_ms), 2),
            "runtime_ms_per_image_median": round(statistics.median(times_ms), 2),
        })
    payload = {"dataset": "synthetic seeded shelf scenes (160x120, 3 rows)",
               "iou_threshold": 0.5, "seeds": SEEDS, "results": rows}
    out = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print("| condition | images | TP | FP | FN | precision | recall | mean IoU | ms/image (mean) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['condition']} | {r['images']} | {r['tp']} | {r['fp']} | {r['fn']} "
              f"| {r['precision']:.4f} | {r['recall']:.4f} | {r['mean_matched_iou']:.4f} "
              f"| {r['runtime_ms_per_image_mean']:.2f} |")
    print(f"\nwrote {out}")
    return payload


if __name__ == "__main__":
    run()
