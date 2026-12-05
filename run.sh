#!/usr/bin/env bash
# run.sh - Build, create a batch of input images, process them on the GPU and
# save everything needed as proof of execution into results/.
#
#   ./run.sh                 100 synthetic images, 5x5 box filter
#   COUNT=300 BOX=7 ./run.sh
#   INPUT=data/my_photos ./run.sh    (use your own PPM/PGM folder, skips generation)
set -euo pipefail
cd "$(dirname "$0")"

COUNT="${COUNT:-100}"
BOX="${BOX:-5}"
BLOCK="${BLOCK:-16}"
INPUT="${INPUT:-data/input}"
OUTPUT="${OUTPUT:-data/output}"

mkdir -p results "$OUTPUT"

echo ">> Building"
make

if [[ "$INPUT" == "data/input" ]]; then
  echo ">> Generating $COUNT synthetic test images in $INPUT"
  python3 scripts/generate_images.py --out "$INPUT" --count "$COUNT"
fi

echo ">> Running batch"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee results/gpu_info.txt
if ! ./bin/batch_image_processor --input "$INPUT" --output "$OUTPUT" \
    --box "$BOX" --block "$BLOCK" --csv results/performance.csv | tee results/run_log.txt; then
  echo "!! Some images failed validation - see results/performance.csv"
fi

echo ">> Building preview and chart"
python3 scripts/make_report.py --input "$INPUT" --output "$OUTPUT" \
    --csv results/performance.csv --out results

echo ">> Done. Proof-of-execution files are in results/"
