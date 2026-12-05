#!/usr/bin/env python3
"""Build proof-of-execution images from a finished run:

  results/preview.png   input | gray | blur | edges for a few images
  results/timing.png    GPU vs CPU time per image against image size
"""
import argparse
import csv
import os

from PIL import Image, ImageDraw

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # chart is optional
    plt = None


def preview(input_dir: str, output_dir: str, out_path: str, rows: int = 4, cell: int = 256) -> None:
    stems = sorted(f[:-4] for f in os.listdir(input_dir) if f.lower().endswith((".ppm", ".pgm")))[:rows]
    if not stems:
        return
    labels = ["input", "grayscale (NPP)", "box blur (NPP)", "Sobel edges (CUDA)"]
    header = 24
    sheet = Image.new("RGB", (cell * 4, header + cell * len(stems)), "white")
    draw = ImageDraw.Draw(sheet)
    for c, label in enumerate(labels):
        draw.text((c * cell + 6, 6), label, fill="black")
    for r, stem in enumerate(stems):
        paths = [
            os.path.join(input_dir, stem + ext)
            for ext in (".ppm", ".pgm")
            if os.path.exists(os.path.join(input_dir, stem + ext))
        ][:1]
        paths += [os.path.join(output_dir, f"{stem}_{s}.pgm") for s in ("gray", "blur", "edges")]
        for c, path in enumerate(paths):
            if not os.path.exists(path):
                continue
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((cell, cell))
                sheet.paste(im, (c * cell, header + r * cell))
    sheet.save(out_path)
    print(f"Wrote {out_path}")


def chart(csv_path: str, out_path: str) -> None:
    if plt is None or not os.path.exists(csv_path):
        return
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    mp = [float(r["megapixels"]) for r in rows]
    gpu = [float(r["gpu_compute_ms"]) for r in rows]
    gpu_total = [float(r["gpu_total_ms"]) for r in rows]
    cpu = [float(r["cpu_ms"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    if any(cpu):
        ax.scatter(mp, cpu, s=14, label="CPU reference", color="#c0504d")
    ax.scatter(mp, gpu_total, s=14, label="GPU incl. transfers", color="#4f81bd", alpha=0.6)
    ax.scatter(mp, gpu, s=14, label="GPU compute only", color="#2e7d32")
    ax.set_xlabel("Image size (megapixels)")
    ax.set_ylabel("Time per image (ms, log scale)")
    ax.set_yscale("log")
    ax.set_title(f"Per-image processing time ({len(rows)} images)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/input")
    p.add_argument("--output", default="data/output")
    p.add_argument("--csv", default="results/performance.csv")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    preview(args.input, args.output, os.path.join(args.out, "preview.png"))
    chart(args.csv, os.path.join(args.out, "timing.png"))


if __name__ == "__main__":
    main()
