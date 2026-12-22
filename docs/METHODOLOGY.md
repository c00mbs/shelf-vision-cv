# Methodology — shelf-vision-cv

## What is being measured, and what is not

This project measures a classical detection pipeline (Gaussian blur →
Otsu threshold → connected components → geometric box filters) on
**synthetic** shelf scenes where ground truth is known exactly. It
does not measure performance on real retail photography, and no
number here should be quoted as if it did.

## Synthetic scene generation

`synthetic.generate_scene(seed, ...)` builds a 160×120 grayscale scene:

- Dark background (value 35), three shelf rows with mid-gray boards (70).
- Products are axis-aligned rectangles (width 14–26 px, height
  55–80% of row height), brightness 150–235, with a darker label band
  pattern (value −45, 3 px in every 9) so interiors are not flat.
- Ground truth is the exact placed rectangle for every product,
  recorded before degradation. Occluded products still count in ground
  truth — the detector is penalised for what it cannot see, which is
  the honest accounting for a counting system.
- Degradations, applied last: horizontal brightness gradient,
  Gaussian noise (σ), salt noise (fraction of pixels forced to 255),
  and dark occluder bars. All randomness comes from
  `random.Random(seed)`, so scenes reproduce bit-for-bit.

Dataset manifest: `eval/dataset.json`. Images are regenerated from
seeds by the eval script rather than committed as binaries.

## Conditions

Seven conditions × 20 seeds (0–19) = 140 scenes: clean; σ ∈ {5, 15,
30}; salt 1% with σ=5; two occluders with σ=5; gradient 80 with σ=5.
One factor changes at a time from a mildly noisy base so each effect
is attributable.

## Metrics

- A prediction matches a ground-truth box if IoU ≥ 0.5; matching is
  greedy one-to-one by descending IoU (`detect.match_boxes`).
- Precision/recall are micro-averaged (TP/FP/FN summed over all 20
  images per condition, then divided).
- Mean matched IoU averages IoU over matched pairs only.
- Runtime is wall-clock per image for `detect_products` only (scene
  generation excluded), mean and median reported in
  `eval/results.json`.

## Known biases in this setup

1. **Brightness separability.** Products (≥150, label bands ≥105) sit
   far above background (35) and shelf (70). Otsu's job is easy here;
   real shelves violate this constantly.
2. **Rectangles.** Fill-ratio filtering exploits the fact that
   products are solid rectangles. Cylinders, bags, and angled
   packaging would break that assumption.
3. **No clutter, no perspective, no reflections.** The occluder and
   gradient conditions are first steps toward those failure modes,
   not representations of them.
4. **Detector parameters were chosen with knowledge of the scene
   generator** (min area/width/height, fill ratio 0.55). This is
   disclosed rather than hidden: the eval measures the pipeline
   family under matched assumptions, and the gradient/occlusion
   conditions show where the assumptions stop holding.

## Failure-mode analysis (from the measured table)

- **Clean < noisy recall (0.9587 vs 1.0000 at σ=15).** Without noise,
  the histogram has sharp modes and Otsu sometimes places the
  threshold inside the product brightness range, splitting products
  at label bands into fragments that fail the height/fill filters.
  Blur plus mild noise smooths the modes and the threshold lands
  between shelf and product. A morphological closing step or a
  two-level threshold would address this; it is left visible as a
  documented failure rather than tuned away in the generator.
- **Gradient recall 0.8614.** A global threshold cannot follow an
  80-level ramp across the frame; dim-side products fall below it.
  Fixes: adaptive/local thresholding, or NCC template matching
  (brightness-invariant, implemented in `template.py`).
- **Occluders (precision 0.9817, recall 0.9499).** Bars split
  products into two components (false positives) and hide others
  (false negatives). Box merging across collinear fragments is the
  classical remedy.

## Reproducing

```bash
python3 -m pytest tests/ -q     # 38 tests
python3 eval/run_eval.py        # synthetic; writes eval/results.json
python3 eval/run_real_eval.py   # real photos/decision/drift; real_results.json
```

Deterministic metrics (TP/FP/FN, precision, recall, IoU) reproduce
exactly; runtime varies with hardware and load.

## v0.2: real photos, decision cost, temporal drift

**Dataset choice.** SKU-110K is the standard shelf-detection
benchmark but is academic/non-commercial with no redistribution
grant — not licence-clean for a public repo. The Grocery Store
Dataset (Klasson et al., WACV 2019) is MIT-licensed; its cost is that
it labels images by class with no bounding boxes. We accept that cost
explicitly: real-photo evaluation reports failure-mode prevalence and
audit workload, never precision/recall. Sample rule (fixed before
seeing outputs): first test-split image per fine-grained class,
81 images, grayscale 96×96 ASCII PGM, per-image source path + SHA-256
in `data/real_sample/manifest.json`. The dataset's downloaded
"iconic" images are excluded (different provenance).

**Failure taxonomy** is defined a priori in operational terms
(zero boxes / merged mass >60% of frame / fragmented >25 boxes /
plausible) in `realdata.py`. "Plausible" is explicitly not "correct".

**Variants** share v0.1 box filters (min_area scaled by pixel count
for 96×96). Adaptive window 31 / offset 10 and closing radius 1 were
chosen from the synthetic failure analysis, not tuned on the real
sample; the real sample then *contradicted* closing, which is
reported as a finding.

**Decision cost** prices FP (auditor glance) vs FN (missed facing)
in stated units with the ratio swept 1–20, because the ratio is a
business choice. On synthetic data the cost is exact; on real photos
only the audit-flag rate (workload) is measurable.

**Temporal drift** ramps the synthetic brightness gradient 0→120
over 7 steps on fixed layouts: validation against degradation over
time, not just a same-day held-out set. Results:
`docs/REAL_DATA_RESULTS.md`.
