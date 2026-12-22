"""Seeded synthetic retail-shelf scene generator. SYNTHETIC DATA ONLY.

Scenes are rectangles ("products") on shelf rows over a dark background,
with optional Gaussian noise, salt noise, brightness gradient, and
occluder bars. Ground truth is the exact placed rectangles. This tests
the classical pipeline under controlled degradation; it is NOT evidence
about real store photographs (see docs/METHODOLOGY.md).
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from .components import Box
from .image import Image


@dataclass
class Scene:
    image: Image
    boxes: list  # list[Box] ground truth, fully/partially visible products
    meta: dict = field(default_factory=dict)


def generate_scene(seed=0, width=160, height=120, rows=3,
                   noise_sigma=0.0, salt_fraction=0.0,
                   occluders=0, gradient=0.0) -> Scene:
    if width < 40 or height < 40:
        raise ValueError("scene too small")
    if not (0.0 <= salt_fraction <= 0.5):
        raise ValueError("salt_fraction must be in 0..0.5")
    if noise_sigma < 0 or occluders < 0:
        raise ValueError("noise_sigma/occluders must be >= 0")
    rng = random.Random(seed)
    background = 35
    grid = [[background] * width for _ in range(height)]
    boxes = []
    row_h = height // rows
    for r in range(rows):
        shelf_y = (r + 1) * row_h - 4
        # shelf board (mid gray, below product brightness, above background)
        for y in range(shelf_y, min(shelf_y + 3, height)):
            for x in range(width):
                grid[y][x] = 70
        x = rng.randint(2, 8)
        while True:
            pw = rng.randint(14, 26)
            ph = rng.randint(int(row_h * 0.55), int(row_h * 0.8))
            if x + pw > width - 2:
                break
            y0 = shelf_y - ph
            value = rng.randint(150, 235)
            # product body with a darker label band, so interiors are not flat
            for yy in range(y0, shelf_y):
                for xx in range(x, x + pw):
                    grid[yy][xx] = value - 45 if (yy - y0) % 9 < 3 else value
            boxes.append(Box(x, y0, x + pw, shelf_y))
            x += pw + rng.randint(3, 9)
    occluder_boxes = []
    for _ in range(occluders):
        ow = rng.randint(6, 14)
        ox = rng.randint(0, width - ow)
        oy = rng.randint(0, height // 2)
        oh = rng.randint(height // 3, height // 2)
        for yy in range(oy, min(oy + oh, height)):
            for xx in range(ox, ox + ow):
                grid[yy][xx] = 55
        occluder_boxes.append(Box(ox, oy, ox + ow, min(oy + oh, height)))
    # degradation last, so ground truth describes placement, not visibility
    for y in range(height):
        for x in range(width):
            v = grid[y][x] + gradient * (x / width - 0.5)
            if noise_sigma:
                v += rng.gauss(0.0, noise_sigma)
            if salt_fraction and rng.random() < salt_fraction:
                v = 255.0
            grid[y][x] = min(255, max(0, round(v)))
    image = Image(width, height, 255, 1, grid)
    meta = {"seed": seed, "width": width, "height": height, "rows": rows,
            "noise_sigma": noise_sigma, "salt_fraction": salt_fraction,
            "occluders": occluders, "gradient": gradient,
            "synthetic": True,
            "occluder_boxes": [b.as_dict() for b in occluder_boxes]}
    return Scene(image=image, boxes=boxes, meta=meta)


def make_template(seed=7, width=18, height=24):
    """A small labelled-product template patch (for NCC tests/eval)."""
    rng = random.Random(seed)
    base = rng.randint(160, 210)
    grid = [[base - 50 if y % 8 < 3 else base + (x % 5)
             for x in range(width)] for y in range(height)]
    return grid
