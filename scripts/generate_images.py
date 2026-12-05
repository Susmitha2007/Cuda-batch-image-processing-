#!/usr/bin/env python3
"""Generate a batch of synthetic RGB test images (binary PPM, P6).

Each image mixes gradients, random circles, rectangles, stripes and noise so the
grayscale, blur and edge stages all produce visibly different output. Sizes vary
across the batch to exercise the GPU pipeline's buffer reuse.

    python3 scripts/generate_images.py --out data/input --count 100
"""
import argparse
import os

import numpy as np


def make_image(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    img = np.empty((height, width, 3), dtype=np.float32)
    img[..., 0] = 255 * xx / max(width - 1, 1)
    img[..., 1] = 255 * yy / max(height - 1, 1)
    img[..., 2] = 128 + 127 * np.sin((xx + yy) / rng.uniform(15, 60))

    for _ in range(rng.integers(5, 15)):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(0.03, 0.2) * min(width, height)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        img[mask] = rng.integers(0, 256, size=3)

    for _ in range(rng.integers(3, 8)):
        x0, y0 = rng.integers(0, width), rng.integers(0, height)
        x1 = min(width, x0 + rng.integers(width // 20, width // 4 + 2))
        y1 = min(height, y0 + rng.integers(height // 20, height // 4 + 2))
        img[y0:y1, x0:x1] = rng.integers(0, 256, size=3)

    period = rng.integers(8, 32)
    stripes = ((xx // period) % 2 == 0) & (yy > height * 0.8)
    img[stripes] = 255 - img[stripes]

    img += rng.normal(0, 6, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def write_ppm(path: str, img: np.ndarray) -> None:
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(img.tobytes())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/input")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--min-size", type=int, default=256)
    p.add_argument("--max-size", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    total_mp = 0.0
    for i in range(args.count):
        w = int(rng.integers(args.min_size, args.max_size + 1))
        h = int(rng.integers(args.min_size, args.max_size + 1))
        write_ppm(os.path.join(args.out, f"img_{i:04d}.ppm"), make_image(rng, w, h))
        total_mp += w * h / 1e6
    print(f"Wrote {args.count} images ({total_mp:.1f} megapixels) to {args.out}")


if __name__ == "__main__":
    main()
