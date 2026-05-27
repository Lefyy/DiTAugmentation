#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

run_for_dataset() {
  local source_dataset="$1"
  local prefix="$2"

  local subset_root="$ROOT_DIR/${prefix}-500-subset"
  local dit_root="$ROOT_DIR/${prefix}-500-subset-dit"

  python subset_dataset.py \
    --dataset-root "$ROOT_DIR/$source_dataset" \
    --output-root "$subset_root" \
    --images-per-class 500 \
    --train-ratio 0.7 \
    --test-ratio 0.15 \
    --val-ratio 0.15

  python train.py \
    --dataset-root "$subset_root" \
    --results-dir "$ROOT_DIR/baseline-${prefix}-500-subset"

  python augmentation/main.py \
    --dataset "$subset_root/train" \
    --output-root "$dit_root"

  for mix_percent in 100 50 25; do
    local mixed_root="$ROOT_DIR/${prefix}-500-${mix_percent}-dit"

    python mix_datasets.py \
      --primary-dataset-root "$subset_root" \
      --secondary-dataset-root "$dit_root" \
      --output-root "$mixed_root" \
      --mix-percent "$mix_percent"

    python train.py \
      --dataset-root "$mixed_root" \
      --results-dir "$ROOT_DIR/dit-${prefix}-500-${mix_percent}"
  done

  python train.py \
    --dataset-root "$subset_root" \
    --results-dir "$ROOT_DIR/randaugment-${prefix}-500-subset" \
    --randaugment

  python train.py \
    --dataset-root "$subset_root" \
    --results-dir "$ROOT_DIR/cutmix-${prefix}-500-subset" \
    --cutmix-alpha 0.2

  python train.py \
    --dataset-root "$subset_root" \
    --results-dir "$ROOT_DIR/mixup-${prefix}-500-subset" \
    --mixup-alpha 0.2
}

run_for_dataset "imagenette2-160" "imagenette"
run_for_dataset "imagewoof2-160" "imagewoof"