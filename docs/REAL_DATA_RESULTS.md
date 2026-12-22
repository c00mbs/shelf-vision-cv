# Real-data results — shelf-vision-cv v0.2

Measured 2026-12-22, `python3 eval/run_real_eval.py` (deterministic;
raw output `eval/real_results.json`). Three parts with different
epistemic status, kept separate on purpose.

## 1. Real photos — failure prevalence, NOT accuracy

81 real grocery-store photographs (Grocery Store Dataset, Klasson et
al. WACV 2019, MIT; one per fine-grained class from the dataset's own
test split, 96×96 grayscale — `data/real_sample/NOTICE.md`). The
source labels images by class and has **no bounding-box ground
truth**, so precision/recall on real photos cannot be computed and is
not claimed anywhere in this repo. What is reported: how often each
pipeline variant fails in operationally defined ways (taxonomy fixed
a priori in `src/shelf_vision/realdata.py`), and the audit-flag
workload (fraction of images a human would be sent to look at).

| variant | plausible | zero boxes | merged mass | fragmented | median boxes | median coverage | audit-flag rate |
|---|---|---|---|---|---|---|---|
| Otsu (v0.1) | 53/81 | 19 | 9 | 0 | 1 | 0.482 | 0.235 |
| adaptive | **72/81** | **9** | 0 | 0 | 3 | 0.383 | **0.111** |
| adaptive+closing | 67/81 | 14 | 0 | 0 | 2 | 0.411 | 0.173 |

"plausible" means none of the failure modes fired — it does **not**
mean the boxes are correct; that is unverifiable without box labels.

Failure analysis by category (adaptive): Fruit 28/28 plausible,
Vegetables 19/22, Packages 25/31 — printed cartons are the hardest
real category (text/graphics break the bright-solid-rectangle
assumption), and all 9 adaptive zero-box failures are Packages (6) or
Vegetables (3). Otsu additionally fuses 9 images into a single
merged mass (6 of them Fruit bins, where one global threshold cannot
separate fruit from bin). Closing *hurts* on real photos (zero-box
9 → 14): erosion after dilation deletes the thin structures adaptive
thresholding finds in printed packaging. That is the opposite of its
synthetic effect (below) — a genuine synthetic/real divergence, left
visible rather than tuned away.

## 2. Synthetic scenes — accuracy and decision cost (ground truth known)

20 seeded scenes per condition, IoU ≥ 0.5, same protocol as v0.1:

| condition | variant | precision | recall | FP | FN |
|---|---|---|---|---|---|
| clean (σ=5) | Otsu | 1.0000 | 0.9971 | 0 | 1 |
| | adaptive | 0.9706 | 0.9735 | 10 | 9 |
| | adaptive+closing | 0.9912 | 0.9971 | 3 | 1 |
| gradient 80 | Otsu | 1.0000 | 0.8614 | 0 | 47 |
| | adaptive | 0.9735 | 0.9735 | 9 | 9 |
| | adaptive+closing | 0.9912 | **0.9971** | 3 | 1 |
| occluders ×2 | Otsu | 0.9817 | 0.9499 | 6 | 17 |
| | adaptive | 0.9578 | 0.9381 | 14 | 21 |
| | adaptive+closing | 0.9879 | **0.9646** | 4 | 12 |
| salt 1% | Otsu | 1.0000 | 0.9941 | 0 | 2 |
| | adaptive | 0.9622 | 0.9764 | 13 | 8 |
| | adaptive+closing | 0.9941 | **0.9971** | 2 | 1 |

Decision cost, pooled over the 80 scenes, in stated units per image
(FP = one auditor glance = 1 unit; FN = missed facing, ratio swept —
these are parameters to argue about, not measured dollars):

| FN:FP ratio | Otsu | adaptive | adaptive+closing | cheapest |
|---|---|---|---|---|
| 1 | 0.912 | 1.163 | **0.338** | adaptive+closing |
| 2 | 1.750 | 1.750 | **0.525** | adaptive+closing |
| 5 | 4.263 | 3.513 | **1.087** | adaptive+closing |
| 10 | 8.450 | 6.450 | **2.025** | adaptive+closing |
| 20 | 16.825 | 12.325 | **3.900** | adaptive+closing |

Adaptive+closing is cheapest at every ratio on synthetic data because
closing removes most of adaptive's false positives while keeping its
gradient recall. But §1 shows closing costs real-photo failures, so
the deployment recommendation is conditional, not absolute: closing
where lighting gradients dominate and packaging is plain; plain
adaptive where printed packaging dominates. Anyone who picks one
variant from the synthetic table alone has not read §1.

## 3. Temporal lighting drift (synthetic sequence)

Same 10 layouts, brightness gradient ramping 0 → 120 in 7 steps —
a shelf camera whose lighting degrades over weeks. Recall:

| gradient | 0 | 20 | 40 | 60 | 80 | 100 | 120 |
|---|---|---|---|---|---|---|---|
| Otsu | 0.994 | 0.947 | 0.906 | 0.871 | 0.830 | 0.795 | 0.714 |
| adaptive+closing | 0.994 | 0.994 | 1.000 | 0.994 | 0.994 | 0.994 | 0.994 |

The global threshold degrades monotonically with drift; the local
threshold is flat. This is the temporal-validation version of the
v0.1 gradient finding: a pipeline validated once, at install-time
lighting, silently rots — validation must be re-run against drift,
not just against a held-out set from the same day.

## Limits

- Real sample is 81 images, one per class, downscaled to 96×96
  grayscale. Colour (the strongest real-world cue separating fruit
  from bins) is discarded by design to keep the pipeline stdlib-only;
  a colour pipeline would do better and this repo does not claim
  otherwise.
- No box ground truth → real-photo numbers are failure prevalence and
  workload only. The next honest step is hand-annotating boxes for
  this sample (81 images is an afternoon) — not done here, not
  implied.
- SKU-110K, the standard shelf-detection benchmark, was considered
  and rejected: academic/non-commercial, no redistribution — not
  licence-clean for a public repo. The Grocery Store Dataset (MIT)
  was chosen for licence, at the cost of box labels.
