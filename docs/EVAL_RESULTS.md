# Evaluation results — shelf-vision-cv

> v0.1 synthetic evaluation, preserved as measured. Real-data v0.2 results: `docs/REAL_DATA_RESULTS.md`.

Measured 2026-12-22 by running `python3 eval/run_eval.py` three times
(Python 3.12, shared/virtualised CPU). Deterministic metrics were
identical across all three runs; runtime ranges below span the three
runs' per-condition means. Raw output of the latest run:
`eval/results.json`. Method: `docs/METHODOLOGY.md`.

**Data is synthetic** (seeded generated scenes, 160×120, 20 images per
condition, IoU ≥ 0.5, micro-averaged). These numbers describe the
pipeline under controlled degradations, not real store photography.

| condition | images | TP | FP | FN | precision | recall | mean matched IoU |
|---|---|---|---|---|---|---|---|
| clean | 20 | 325 | 0 | 14 | 1.0000 | 0.9587 | 0.9843 |
| noise_sigma_5 | 20 | 338 | 0 | 1 | 1.0000 | 0.9971 | 0.9776 |
| noise_sigma_15 | 20 | 339 | 0 | 0 | 1.0000 | 1.0000 | 0.9777 |
| noise_sigma_30 | 20 | 339 | 0 | 0 | 1.0000 | 1.0000 | 0.9682 |
| salt_1pct | 20 | 337 | 0 | 2 | 1.0000 | 0.9941 | 0.9363 |
| occluders_2 | 20 | 322 | 6 | 17 | 0.9817 | 0.9499 | 0.9695 |
| gradient_80 | 20 | 292 | 0 | 47 | 1.0000 | 0.8614 | 0.9686 |

Ground-truth products per condition: 339 (same seeds/layouts; only
degradation changes).

## Runtime

- Per-image detection time (mean over 20 images, per condition):
  **75.7–103.1 ms** across the three runs. Most condition means fell
  in 75.7–85.6 ms; two condition means in the first run reached
  99.4 ms and 103.1 ms under shared-CPU contention. Report the
  range, not a point value.
- Test suite: 26 tests, all passing in each of the three runs
  (~0.4 s per run).

## Reading these numbers honestly

- Precision of 1.0000 in six of seven conditions reflects how
  separable synthetic bright rectangles are from a dark background,
  plus area/fill filtering that removes salt-noise blobs. It is not
  evidence about real shelves.
- The informative results are the failures: clean-scene label-band
  splitting (recall 0.9587), gradient sensitivity (0.8614), and
  occlusion splitting/hiding (0.9499 recall, the only false
  positives). See `docs/METHODOLOGY.md` for analysis and classical
  remedies.
