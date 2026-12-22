#!/usr/bin/env python3
"""Real-data + decision-cost evaluation (v0.2).

Three parts, with different epistemic status -- kept separate on
purpose:

1. REAL PHOTOS (data/real_sample, Grocery Store Dataset test split,
   MIT): no box ground truth exists, so this reports failure-mode
   prevalence and audit-flag workload per pipeline variant and per
   category. Never precision/recall.
2. SYNTHETIC SCENES (known ground truth): the same variants scored
   properly, plus decision-cost sweep (FP glance vs FN missed facing).
3. TEMPORAL DRIFT (synthetic sequence): lighting gradient ramps up
   step by step -- a shelf camera whose lighting degrades over weeks
   -- recall tracked per step for global vs adaptive threshold.

Deterministic; writes eval/real_results.json.
"""
import collections
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shelf_vision.decision import audit_flag, cost_sweep  # noqa: E402
from shelf_vision.detect import detect_products, match_boxes  # noqa: E402
from shelf_vision.realdata import classify_failure, load_sample  # noqa: E402
from shelf_vision.synthetic import generate_scene  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
# Same box filters as v0.1 synthetic eval; min_area scaled by pixel
# count for 96x96 real photos (120 * 9216/19200 = 57.6 -> 58).
REAL_KW = dict(min_area=58, min_width=8, min_height=10)
VARIANTS = {
    "otsu": dict(method="otsu"),
    "adaptive": dict(method="adaptive", adaptive_window=31,
                     adaptive_offset=10.0),
    "adaptive+closing": dict(method="adaptive", adaptive_window=31,
                             adaptive_offset=10.0, close_radius=1),
}


def real_photos():
    sample = list(load_sample(os.path.join(ROOT, "data", "real_sample")))
    out = {}
    for name, kw in VARIANTS.items():
        failures = collections.Counter()
        by_cat = collections.defaultdict(collections.Counter)
        boxes_per, coverages, flags, times = [], [], 0, []
        for entry, grid in sample:
            start = time.perf_counter()
            boxes, info = detect_products(grid, **REAL_KW, **kw)
            times.append((time.perf_counter() - start) * 1000)
            mode = classify_failure(boxes, len(grid[0]), len(grid))
            failures[mode] += 1
            by_cat[entry["category"]][mode] += 1
            boxes_per.append(len(boxes))
            coverages.append(info["coverage"])
            flags += audit_flag(boxes, info["coverage"])
        out[name] = {
            "images": len(sample),
            "failures": dict(failures),
            "failures_by_category": {c: dict(v) for c, v in
                                     sorted(by_cat.items())},
            "median_boxes": statistics.median(boxes_per),
            "mean_boxes": round(statistics.mean(boxes_per), 2),
            "median_coverage": round(statistics.median(coverages), 4),
            "audit_flag_rate": round(flags / len(sample), 4),
            "runtime_ms_median": round(statistics.median(times), 2),
        }
    return out


def synthetic():
    conditions = {
        "clean": dict(noise_sigma=5.0),
        "gradient_80": dict(noise_sigma=5.0, gradient=80.0),
        "occluders_2": dict(noise_sigma=5.0, occluders=2),
        "salt_1pct": dict(noise_sigma=5.0, salt_fraction=0.01),
    }
    out = {}
    for cond, ckw in conditions.items():
        out[cond] = {}
        for name, kw in VARIANTS.items():
            tp = fp = fn = 0
            for seed in range(20):
                scene = generate_scene(seed=seed, **ckw)
                boxes, _ = detect_products(scene.image.pixels, **kw)
                r = match_boxes(boxes, scene.boxes, iou_threshold=0.5)
                tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
            out[cond][name] = {
                "tp": tp, "fp": fp, "fn": fn, "images": 20,
                "precision": round(tp / (tp + fp), 4) if tp + fp else 1.0,
                "recall": round(tp / (tp + fn), 4) if tp + fn else 1.0,
            }
    # Decision cost on the hardest lighting condition + clean pooled.
    pooled = {}
    for name in VARIANTS:
        tp = sum(out[c][name]["tp"] for c in out)
        fp = sum(out[c][name]["fp"] for c in out)
        fn = sum(out[c][name]["fn"] for c in out)
        pooled[name] = (tp, fp, fn, 20 * len(out))
    sweep = cost_sweep(pooled)
    costs = {str(ratio): {"costs_per_image": {k: round(v, 3) for k, v
                                              in s["costs"].items()},
                          "best": s["best"]}
             for ratio, s in sweep.items()}
    return out, costs


def temporal_drift():
    """Gradient ramps 0 -> 120 over 7 steps (same 10 seeds/layouts):
    recall per step. A global threshold should degrade monotonically;
    the question is whether adaptive actually holds."""
    steps = []
    for gradient in (0, 20, 40, 60, 80, 100, 120):
        row = {"gradient": gradient}
        for name in ("otsu", "adaptive+closing"):
            tp = fn = 0
            for seed in range(10):
                scene = generate_scene(seed=seed, noise_sigma=5.0,
                                       gradient=float(gradient))
                boxes, _ = detect_products(scene.image.pixels,
                                           **VARIANTS[name])
                r = match_boxes(boxes, scene.boxes, iou_threshold=0.5)
                tp += r["tp"]; fn += r["fn"]
            row[name] = round(tp / (tp + fn), 4)
        steps.append(row)
    return steps


def main():
    real = real_photos()
    synth, costs = synthetic()
    drift = temporal_drift()
    payload = {"real_photos": real, "synthetic": synth,
               "decision_cost_pooled_synthetic": costs,
               "temporal_lighting_drift_recall": drift}
    out_path = os.path.join(os.path.dirname(__file__), "real_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("== REAL PHOTOS (81, no box GT: failure prevalence only) ==")
    for name, r in real.items():
        print(f"{name:18s} failures={r['failures']} "
              f"median_boxes={r['median_boxes']} "
              f"median_coverage={r['median_coverage']} "
              f"audit_flag_rate={r['audit_flag_rate']}")
    print("\n== SYNTHETIC (20 scenes/condition, IoU>=0.5) ==")
    for cond, variants in synth.items():
        for name, r in variants.items():
            print(f"{cond:14s} {name:18s} P={r['precision']:.4f} "
                  f"R={r['recall']:.4f} FP={r['fp']} FN={r['fn']}")
    print("\n== DECISION COST (pooled synthetic, units/image) ==")
    for ratio, s in costs.items():
        print(f"FN:FP={ratio}: {s['costs_per_image']} best={s['best']}")
    print("\n== TEMPORAL LIGHTING DRIFT (recall) ==")
    for row in drift:
        print(row)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
