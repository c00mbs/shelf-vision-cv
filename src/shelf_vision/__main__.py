"""CLI: python -m shelf_vision scene.pgm [--config config.json]"""
import argparse
import json
import sys
from .config import load_config
from .detect import detect_products
from .image import read_image


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shelf_vision",
                                 description="Detect bright shelf products in a PGM/PPM image.")
    ap.add_argument("image", help="path to a .pgm/.ppm file")
    ap.add_argument("--config", default=None, help="path to config JSON")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    img = read_image(args.image).to_gray().scaled_to_255()
    boxes, info = detect_products(
        img.pixels, min_area=cfg["min_area"], min_width=cfg["min_width"],
        min_height=cfg["min_height"],
        max_area_fraction=cfg["max_area_fraction"], blur=cfg["blur"])
    print(json.dumps({"image": args.image, "info": info,
                      "boxes": [b.as_dict() for b in boxes]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
