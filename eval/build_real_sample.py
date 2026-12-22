#!/usr/bin/env python3
"""Build the committed real-photo sample from a Grocery Store Dataset zip.

Dev-only tool (needs Pillow for JPEG decoding; the library and CI stay
stdlib-only and read the committed ASCII PGM output). Selection rule,
fixed before looking at any detector output: from the dataset's own
test.txt, take the first image (sorted by path) of each of the 81
fine-grained classes. No cherry-picking by appearance or score.
Each image: grayscale, resized to 96x96, written as ASCII PGM (P2).

Usage: python3 eval/build_real_sample.py /path/to/GroceryStoreDataset.zip
Source: https://github.com/marcusklasson/GroceryStoreDataset (MIT).
Only natural images are used; the dataset's downloaded "iconic"
product images are excluded (different provenance).
"""
import hashlib
import io
import json
import os
import sys
import zipfile

from PIL import Image  # dev-only dependency, documented above

SIZE = 96
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "real_sample")


def main(zip_path):
    zf = zipfile.ZipFile(zip_path)
    prefix = next(n for n in zf.namelist() if n.endswith("dataset/test.txt"))
    root = prefix[: -len("dataset/test.txt")]
    lines = zf.read(prefix).decode().strip().splitlines()
    chosen = {}
    for line in sorted(lines):
        path, fine, coarse = [p.strip() for p in line.split(",")]
        parts = path.split("/")  # test/<Category>/<Coarse>/<Fine>/<file>
        key = (parts[1], parts[-2])
        if key not in chosen:
            chosen[key] = (path, int(fine), int(coarse), parts[-3])
    os.makedirs(OUT, exist_ok=True)
    entries = []
    for (category, fine_name), (path, fine, coarse, coarse_name) in \
            sorted(chosen.items()):
        raw = zf.read(root + "dataset/" + path)
        img = Image.open(io.BytesIO(raw)).convert("L").resize(
            (SIZE, SIZE), Image.LANCZOS)
        fname = f"{category.lower()}_{fine_name.lower().replace('-', '_')}.pgm"
        pixels = list(img.getdata())
        with open(os.path.join(OUT, fname), "w", encoding="ascii") as fh:
            fh.write(f"P2\n{SIZE} {SIZE}\n255\n")
            for y in range(SIZE):
                fh.write(" ".join(str(pixels[y * SIZE + x])
                                   for x in range(SIZE)) + "\n")
        entries.append({
            "file": fname, "category": category, "fine_class": fine_name,
            "coarse_class": coarse_name, "fine_label": fine,
            "coarse_label": coarse, "source_path": path,
            "source_sha256": hashlib.sha256(raw).hexdigest(),
        })
    manifest = {
        "dataset": "Grocery Store Dataset (Klasson, Zhang & Kjellstrom, "
                   "WACV 2019)",
        "source_url": "https://github.com/marcusklasson/GroceryStoreDataset",
        "license": "MIT (see NOTICE.md)",
        "split": "test (dataset's own split; first image per fine class, "
                 "sorted by path)",
        "transform": f"grayscale, resized to {SIZE}x{SIZE}, ASCII PGM (P2)",
        "box_ground_truth": None,
        "note": "Class labels only -- no bounding boxes exist in the "
                "source dataset. Real-photo results are failure-mode "
                "prevalence, never precision/recall.",
        "images": entries,
    }
    with open(os.path.join(OUT, "manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"wrote {len(entries)} images + manifest.json to {OUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
