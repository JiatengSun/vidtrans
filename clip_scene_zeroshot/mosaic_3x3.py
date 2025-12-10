#!/usr/bin/env python3
# mosaic_3x3.py
# Make 3x3 mosaics from all images in a folder.
# - One mosaic per 9 images.
# - Last mosaic padded with black if fewer than 9.
# - Preserves aspect via letterboxing (no distortion).

import os
import math
import argparse
from PIL import Image

def natural_sort_key(s: str):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]

def list_images(d):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in exts]
    files.sort(key=natural_sort_key)
    return [os.path.join(d, f) for f in files]

def letterbox(im: Image.Image, cell_w: int, cell_h: int, bg=(0,0,0)) -> Image.Image:
    # Fit inside (cell_w x cell_h) without distortion, pad with black
    w, h = im.size
    if w == 0 or h == 0:
        return Image.new("RGB", (cell_w, cell_h), bg)
    scale = min(cell_w / w, cell_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    im_resized = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (cell_w, cell_h), bg)
    x = (cell_w - nw) // 2
    y = (cell_h - nh) // 2
    canvas.paste(im_resized, (x, y))
    return canvas

def make_mosaic(images, out_path, grid=(3,3), cell=(320, 180), bg=(0,0,0), quality=90):
    cols, rows = grid
    cell_w, cell_h = cell
    W, H = cols*cell_w, rows*cell_h
    mosaic = Image.new("RGB", (W, H), bg)

    for i in range(rows*cols):
        r, c = divmod(i, cols)
        x0, y0 = c*cell_w, r*cell_h
        if i < len(images):
            try:
                im = Image.open(images[i]).convert("RGB")
            except Exception:
                im = Image.new("RGB", (cell_w, cell_h), bg)
            tile = letterbox(im, cell_w, cell_h, bg)
        else:
            tile = Image.new("RGB", (cell_w, cell_h), bg)
        mosaic.paste(tile, (x0, y0))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    mosaic.save(out_path, quality=quality)

def main():
    ap = argparse.ArgumentParser(description="Build 3x3 mosaics from images in a folder.")
    ap.add_argument("--input-dir", required=True, help="Folder containing images (e.g., out/clip_zeroshot/thumbs)")
    ap.add_argument("--output-dir", default="out/clip_zeroshot/mosaic", help="Where to write mosaics")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cell-w", type=int, default=320, help="Cell width in pixels")
    ap.add_argument("--cell-h", type=int, default=180, help="Cell height in pixels")
    ap.add_argument("--prefix", default="mosaic", help="Output filename prefix")
    args = ap.parse_args()

    imgs = list_images(args.input_dir)
    if not imgs:
        raise SystemExit(f"No images found in {args.input_dir}")

    grid_n = args.cols * args.rows
    for k in range(0, len(imgs), grid_n):
        chunk = imgs[k:k+grid_n]
        idx = k // grid_n + 1
        out_name = f"{args.prefix}_{idx:03d}.jpg"
        out_path = os.path.join(args.output_dir, out_name)
        make_mosaic(chunk, out_path,
                    grid=(args.cols, args.rows),
                    cell=(args.cell_w, args.cell_h))
        print(f"Wrote {out_path} ({len(chunk)}/{grid_n} images)")

if __name__ == "__main__":
    main()
