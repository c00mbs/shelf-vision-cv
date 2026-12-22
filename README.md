# shelf-vision-cv

Classical computer vision implemented from scratch in pure Python
(standard library only, no numpy/OpenCV): Netpbm image I/O, convolution
kernels, Otsu thresholding, connected-components labelling, normalized
cross-correlation template matching, and a seeded synthetic retail-shelf
scene generator with exact ground-truth boxes.

The point is inspectability. Every stage of the detection pipeline —
blur, threshold, components, box filtering — is small, readable code
whose intermediate output can be dumped and checked by eye. There is no
learned model and no hidden preprocessing.

## Problem

Counting and locating products on a retail shelf is a canonical
operations problem. Modern answers use trained detectors; this project
asks how far the classical toolkit (thresholding + connected components
+ template matching) gets on controlled scenes, where it breaks, and
what it costs in runtime — with every number measured, not asserted.

## Architecture

```
src/shelf_vision/
  image.py       PGM/PPM parser+writer (P2/P3 ASCII, P5/P6 binary, 8/16-bit)
  filters.py     convolution: box blur, Gaussian, sharpen, Sobel (mag+angle)
  threshold.py   histogram, Otsu threshold, binarization
  components.py  two-pass union-find labelling, Box geometry + IoU
  template.py    normalized cross-correlation matching + NMS
  synthetic.py   seeded shelf-scene generator (SYNTHETIC data, ground truth)
  detect.py      pipeline: Gaussian blur -> Otsu -> components -> box filters
                 + greedy IoU matching for evaluation
  config.py      strict JSON config validation (unknown keys are errors)
  __main__.py    CLI: detect in a PGM/PPM, print boxes as JSON
eval/            labelled synthetic dataset manifest + run_eval.py
tests/           26 tests importing the real modules
docs/            METHODOLOGY.md, EVAL_RESULTS.md
```

Detection pipeline: Gaussian blur → Otsu threshold (bright foreground)
→ 4-connected components → filters on area, width, height, and fill
ratio (solid rectangles vs noise blobs) → bounding boxes sorted by
position.

## Quickstart

Requires Python ≥ 3.10. No runtime dependencies.

```bash
# generate a synthetic scene and detect in it
PYTHONPATH=src python3 -c "
from shelf_vision.synthetic import generate_scene
from shelf_vision.image import write_image
scene = generate_scene(seed=1, noise_sigma=5.0)
write_image(scene.image, 'scene.pgm')
print('ground truth boxes:', len(scene.boxes))
"
PYTHONPATH=src python3 -m shelf_vision scene.pgm --config config.example.json

# tests and evaluation (pytest is a dev-only dependency)
pip install pytest
python3 -m pytest tests/ -q
python3 eval/run_eval.py
```

Library use:

```python
from shelf_vision import generate_scene, detect_products, match_boxes

scene = generate_scene(seed=1, noise_sigma=15.0)   # synthetic, seeded
boxes, info = detect_products(scene.image.pixels)
print(info)                                        # Otsu threshold, counts
print(match_boxes(boxes, scene.boxes))             # precision/recall/IoU
```

## Measured results (synthetic data only)

20 seeded 160×120 scenes per condition, IoU ≥ 0.5 matching,
micro-averaged. Full method and caveats in `docs/METHODOLOGY.md`;
full table in `docs/EVAL_RESULTS.md`. Reproduce with
`python3 eval/run_eval.py`.

| condition | precision | recall | mean matched IoU |
|---|---|---|---|
| clean | 1.0000 | 0.9587 | 0.9843 |
| Gaussian noise σ=15 | 1.0000 | 1.0000 | 0.9777 |
| Gaussian noise σ=30 | 1.0000 | 1.0000 | 0.9682 |
| salt noise 1% (+σ=5) | 1.0000 | 0.9941 | 0.9363 |
| 2 occluder bars (+σ=5) | 0.9817 | 0.9499 | 0.9695 |
| brightness gradient 80 (+σ=5) | 1.0000 | 0.8614 | 0.9686 |

Runtime: roughly 76–103 ms per 160×120 image in pure Python across
three measured runs on shared CI-class CPU (condition means; see
`docs/EVAL_RESULTS.md`). That is the honest cost of no numpy.

Two findings worth noting because they are failure modes, not
trophies: (1) clean scenes score *worse* on recall than noisy ones —
with no noise, Otsu can split products at their darker label bands;
mild noise + blur merges the bands back. (2) A strong brightness
gradient is the hardest condition (recall 0.8614): a single global
threshold is the wrong tool for uneven lighting, which is exactly
where adaptive thresholding or NCC template matching (included here)
earn their place.

## Limits (read before believing anything)

- **All evaluation data is synthetic** — bright rectangles on a dark
  background with controlled degradations. Precision near 1.0 says the
  pipeline works when foreground/background are separable by
  brightness; it says nothing about real store photographs, where
  packaging, reflections, perspective, and clutter dominate.
- Assumes products are brighter than the background and roughly
  rectangular and axis-aligned. No rotation, scale-space, or learned
  features.
- Template matching is brute force O(W·H·tw·th): fine for small
  images/templates, not a production search strategy.
- Pure Python: ~0.1 s per small image. A vectorized implementation
  would be orders of magnitude faster; speed was traded for
  transparency.
- PGM/PPM only. No JPEG/PNG decoding (that would need a dependency
  or a codec project of its own).

## Design decisions

- **Stdlib only** so every algorithm is visible in the source; nothing
  is delegated to a library call.
- **Deterministic everywhere**: seeded scene generation, smallest-t
  tie-breaking in Otsu, sorted outputs. Eval numbers reproduce exactly
  (runtime aside).
- **Explicit border handling** in convolution (`clamp`/`zero`/`reflect`)
  instead of a hidden padding choice.
- **Strict config validation**: unknown keys and wrong types are
  errors, including the bool-is-an-int trap.
- **NCC over SSD** for template matching because it is invariant to
  affine brightness change — the gradient condition above shows why
  that matters on shelves.

## License

MIT — see `LICENSE`. Contributing: `CONTRIBUTING.md`. Security:
`SECURITY.md`. Changes: `CHANGELOG.md`.
