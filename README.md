# GPU-Accelerated Batch Image Processing with CUDA and NPP


**Author:** Nara Guna Susmitha
**Course:** CUDA at Scale for the Enterprise, capstone project

## What this project does

The program takes a **folder of images** (hundreds of them, in different sizes) and runs each one through a three-stage GPU pipeline:

| Stage | Operation | Implementation |
|---|---|---|
| 1 | RGB → grayscale (BT.601 weights) | NVIDIA NPP `nppiRGBToGray_8u_C3C1R_Ctx` |
| 2 | K×K box (mean) filter, replicated borders | NVIDIA NPP `nppiFilterBoxBorder_8u_C1R_Ctx` |
| 3 | Sobel edge detection (\|Gx\| + \|Gy\|) | Custom CUDA kernel using shared-memory tiles |

For every image it saves all three stage outputs. It also runs a CPU version of the same pipeline, checks that each GPU stage gives the same result, and records GPU and CPU timings in a CSV file. At the end it prints a batch summary with throughput (megapixels/s) and speedup.

## Key design points

- **True batch processing.** The program walks a whole directory, and the images do not all have to be the same size. Device buffers are allocated with `cudaMallocPitch`, kept for the next image, and enlarged only when a bigger image arrives, so 300 images do not cost 300 rounds of allocation.
- **Stream-aware NPP.** Every NPP call uses the `_Ctx` API with an explicit `NppStreamContext` on a non-blocking CUDA stream. This is the API current CUDA versions support; the older non-context functions are deprecated.
- **Shared-memory Sobel kernel.** Each thread block loads its tile plus a 1-pixel border into shared memory once. Without this, every pixel would be read from global memory nine times.
- **Honest timing.** CUDA events measure two things separately: *compute only* (NPP calls plus the kernel) and *total* (including host↔device copies). A warm-up run is done first so that CUDA initialisation time is not counted against the first image.
- **Stage-by-stage validation.** Each GPU stage is compared with a CPU result computed from that stage's own GPU input, so a rounding difference in one stage is not carried into the next. NPP stages are allowed ±1 for rounding; the custom Sobel kernel must match exactly.
- **No image-library dependency in C++.** Images are read and written as binary PPM/PGM. Python helper scripts generate test data, convert real photos and produce the proof-of-execution images.

## Repository structure

```text
include/
  image_io.h          PPM/PGM image struct, reader and writer
  cpu_reference.h     CPU versions of every stage (validation and speedup)
  gpu_pipeline.h      GpuPipeline class: stream, NPP context, buffers, events
src/
  main.cu             CLI, directory walk, batch loop, CSV log, summary
  gpu_pipeline.cu     NPP calls, tiled Sobel kernel, timing
  cpu_reference.cpp   CPU gray / box / Sobel
  image_io.cpp        PNM I/O
scripts/
  generate_images.py  creates N synthetic RGB test images of varying size
  convert_to_ppm.py   converts JPG/PNG/etc. photos to PPM
  make_report.py      writes results/preview.png and results/timing.png
notebooks/
  colab_run.ipynb     one-click run on a Google Colab GPU
Makefile
run.sh                build → generate data → run → report
results/              proof of execution (log, CSV, GPU info, images)
```

## Requirements

- NVIDIA GPU with a CUDA driver. Any CUDA GPU works; Colab's free T4 is fine.
- CUDA Toolkit 11.0 or newer (`nvcc`, NPP libraries; C++17 is required)
- GNU Make, Python 3 with `numpy`, `Pillow`, `matplotlib`

If you don't have an NVIDIA GPU, use `notebooks/colab_run.ipynb` on Google Colab with **Runtime → Change runtime type → T4 GPU**.

## Build and run

```bash
make                       # builds bin/batch_image_processor
./run.sh                   # 100 synthetic images, 5x5 box filter
COUNT=300 BOX=7 ./run.sh   # larger batch, bigger blur
```

Run on real photos (for example the USC-SIPI image database):

```bash
python3 scripts/convert_to_ppm.py --src path/to/photos --out data/real
INPUT=data/real ./run.sh
```

Run the program directly:

```bash
./bin/batch_image_processor --input data/input --output data/output --box 5 --block 16
```

| Option | Meaning | Default |
|---|---|---|
| `--input DIR` | folder of `.ppm` / `.pgm` images | required |
| `--output DIR` | where `<name>_gray.pgm`, `_blur.pgm`, `_edges.pgm` go | `data/output` |
| `--csv FILE` | per-image timing and validation log | `results/performance.csv` |
| `--box K` | box filter size (odd, 3–15) | 5 |
| `--block N` | CUDA block is N×N threads (1–32) | 16 |
| `--limit N` | process at most N images | all |
| `--no-cpu` | skip CPU reference (faster, no validation) | off |

## Proof of execution

`run.sh` writes everything to `results/`:

- `gpu_info.txt`: output of `nvidia-smi` for the GPU that ran the job
- `run_log.txt`: full console output: device info, one line per image, summary
- `performance.csv`: per-image size, GPU compute/total ms, CPU ms, speedup, max differences, PASS/FAIL
- `preview.png`: input → gray → blur → edges for the first images
- `timing.png`: GPU vs CPU time per image plotted against image size

## Results

> Fill this in from your own `results/run_log.txt` after running. Do not use made-up numbers.

| Item | Value |
|---|---|
| GPU | _e.g. Tesla T4_ |
| CUDA / NPP version | |
| Images processed | |
| Total megapixels | |
| GPU compute time (total) | |
| GPU time incl. transfers | |
| CPU reference time | |
| Speedup (compute / with transfers) | |
| Validation | _N PASS, 0 FAIL_ |

![Pipeline preview](results/preview.png)
![Timing chart](results/timing.png)

## Observations and lessons learned

- *Transfers dominate.* For small images, the time spent copying data between host and device can be larger than the time the GPU spends computing, which is why the log reports both timings. Write down the image size at which the GPU starts to win in your run.
- *NPP vs. custom kernels.* NPP gave fast, well-tested grayscale and box filtering with very little code. The Sobel stage was written by hand to practise shared-memory tiling.
- *Rounding.* NPP's fixed-point rounding can differ from simple integer CPU code by 1 grey level, so the validation allows that difference for the NPP stages and nothing more.
- *Possible next steps:* overlap copies and compute for several images using multiple streams and pinned memory; use `nppiFilterSobel*` and compare it with the custom kernel; read JPEGs directly with nvJPEG.
