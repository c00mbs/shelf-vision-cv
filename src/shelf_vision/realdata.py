"""Real-photo sample: loader + operational failure taxonomy.

The committed sample (``data/real_sample/``) is 81 real grocery-store
photographs from the Grocery Store Dataset (Klasson, Zhang &
Kjellstrom, WACV 2019; MIT License -- see data/real_sample/NOTICE.md),
one per fine-grained class from the dataset's own *test* split,
converted to 96x96 grayscale ASCII PGM so the stdlib-only pipeline can
read them and the files stay diffable text.

Honesty boundary: that dataset labels images by class; it has NO
bounding-box ground truth. So on real photos this project reports
detector *behaviour* -- box counts, foreground coverage, and the
prevalence of operationally defined failure modes below -- never
precision/recall. Accuracy claims live only on the synthetic scenes
where ground truth exists. Anyone quoting a real-photo accuracy
number from this repo is misquoting it.
"""
from __future__ import annotations
import json
import os

from .image import read_image

# Failure taxonomy, defined a priori (before looking at sample outputs)
# in terms of what a shelf-audit operator would see:
#   zero_boxes      nothing detected: empty shelf or total failure
#   merged_mass     one box covers >60% of frame: items fused into a blob
#   fragmented      >25 boxes: texture/print shattering into pieces
#   plausible       none of the above (NOT "correct" -- unverifiable here)
MERGED_MASS_FRACTION = 0.60
FRAGMENTED_BOXES = 25


def classify_failure(boxes, width, height):
    if not boxes:
        return "zero_boxes"
    if max(b.area for b in boxes) > MERGED_MASS_FRACTION * width * height:
        return "merged_mass"
    if len(boxes) > FRAGMENTED_BOXES:
        return "fragmented"
    return "plausible"


def load_manifest(sample_dir):
    """Return list of manifest entries (dicts) from manifest.json."""
    with open(os.path.join(sample_dir, "manifest.json"),
              encoding="utf-8") as fh:
        manifest = json.load(fh)
    return manifest["images"]


def load_sample(sample_dir):
    """Yield (entry, grayscale grid) for each committed real photo."""
    for entry in load_manifest(sample_dir):
        image = read_image(os.path.join(sample_dir, entry["file"]))
        yield entry, image.to_gray().scaled_to_255().pixels
