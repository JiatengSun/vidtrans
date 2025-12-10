#!/usr/bin/env bash
set -euo pipefail
VID=${1:-/home/haikun/sjt/vidtrans/test2.mkv}
python clip_scene_zeroshot.py \
  --video "$VID" \
  --fps 1.0 \
  --penalty 12.0 \
  --min-gap-s 5.0 \
  --smooth-win 5 \
  --verbose \
  --out-json out/clip_zeroshot/results.json \
  --out-txt  out/clip_zeroshot/predicted_boundaries.txt
