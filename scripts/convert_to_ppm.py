#!/usr/bin/env python3
"""Convert a folder of ordinary images (JPG, PNG, BMP, TIFF...) to PPM so they
can be processed by the CUDA program. Useful for running on real photos, e.g.
the USC-SIPI image database suggested by the course.

    python3 scripts/convert_to_ppm.py --src ~/photos --out data/real
    INPUT=data/real ./run.sh
"""
import argparse
import os

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--out", default="data/real")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    n = 0
    for name in sorted(os.listdir(args.src)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in EXTS:
            continue
        with Image.open(os.path.join(args.src, name)) as im:
            im.convert("RGB").save(os.path.join(args.out, stem + ".ppm"))
        n += 1
    print(f"Converted {n} images to {args.out}")


if __name__ == "__main__":
    main()
