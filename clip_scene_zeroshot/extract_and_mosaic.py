#!/usr/bin/env python3
# extract_and_mosaic.py
# - Extract thumbnails at given timestamps using ffmpeg
# - Make 3x3 mosaics from the extracted thumbs (pads with black)

import os
import sys
import argparse
import subprocess
from pathlib import Path
from PIL import Image

def log(x): print(x, flush=True)

def run_ffmpeg_frame(ffmpeg, video, ts_hms_comma, out_path):
    """
    Extract a single frame using ffmpeg at HH:MM:SS,mmm.
    ffmpeg expects '.', not ',', so we convert.
    """
    tsdot = ts_hms_comma.replace(',', '.')  # 00:00:49,000 -> 00:00:49.000
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-hide_banner", "-nostats", "-y",
        "-ss", tsdot, "-i", str(video),
        "-frames:v", "1", str(out_path)
    ]
    # If you want progress text, drop "-nostats", or handle -progress pipe:2.
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        # show last part of stderr for debugging
        sys.stderr.write(res.stderr[-2000:] + "\n")
        raise RuntimeError(f"ffmpeg failed at {ts_hms_comma}")

def sanitize_for_filename(s: str) -> str:
    # Replace characters that don't play nicely in filenames
    return s.replace(':', '_').replace(',', '_').replace('.', '_').strip()

def natural_sort_key(s: str):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]

def list_images(d):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [f for f in os.listdir(d) if Path(f).suffix.lower() in exts]
    files.sort(key=natural_sort_key)
    return [str(Path(d) / f) for f in files]

def letterbox(im: Image.Image, cell_w: int, cell_h: int, bg=(0,0,0)) -> Image.Image:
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

def make_mosaic(images, out_path, cols=3, rows=3, cell_w=320, cell_h=180, bg=(0,0,0), quality=90):
    W, H = cols * cell_w, rows * cell_h
    mosaic = Image.new("RGB", (W, H), bg)
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w, r * cell_h
        if i < len(images):
            try:
                im = Image.open(images[i]).convert("RGB")
            except Exception:
                im = Image.new("RGB", (cell_w, cell_h), bg)
            tile = letterbox(im, cell_w, cell_h, bg)
        else:
            tile = Image.new("RGB", (cell_w, cell_h), bg)
        mosaic.paste(tile, (x0, y0))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    mosaic.save(out_path, quality=quality)

def main():
    ap = argparse.ArgumentParser(description="Extract thumbs at timestamps and build 3x3 mosaics.")
    ap.add_argument("--video", required=True, help="Input video path")
    ap.add_argument("--timestamps", default="out/clip_zeroshot/predicted_boundaries.txt",
                    help="Text file with HH:MM:SS,mmm per line")
    ap.add_argument("--thumbs-dir", default="out/clip_zeroshot/thumbs",
                    help="Output folder for thumbnails")
    ap.add_argument("--mosaic-dir", default="out/clip_zeroshot/mosaic",
                    help="Output folder for mosaics")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cell-w", type=int, default=320)
    ap.add_argument("--cell-h", type=int, default=180)
    ap.add_argument("--prefix", default="mosaic")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable name or path")
    args = ap.parse_args()

    video = Path(args.video)
    ts_file = Path(args.timestamps)
    thumbs_dir = Path(args.thumbs_dir)
    mosaic_dir = Path(args.mosaic_dir)

    if not video.exists():
        raise SystemExit(f"Video not found: {video}")
    if not ts_file.exists():
        raise SystemExit(f"Timestamps file not found: {ts_file}")

    # 1) Extract thumbnails
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    timestamps = [ln.strip() for ln in ts_file.read_text().splitlines() if ln.strip()]
    log(f"[extract] {len(timestamps)} timestamps from {ts_file}")

    for ts in timestamps:
        name = sanitize_for_filename(ts) + ".jpg"
        out_path = thumbs_dir / name
        run_ffmpeg_frame(args.ffmpeg, video, ts, out_path)

    # 2) Build mosaics (3x3 by default)
    imgs = list_images(str(thumbs_dir))
    if not imgs:
        raise SystemExit(f"No images found in {thumbs_dir}")

    grid_n = args.cols * args.rows
    for k in range(0, len(imgs), grid_n):
        chunk = imgs[k:k+grid_n]
        idx = k // grid_n + 1
        out_name = f"{args.prefix}_{idx:03d}.jpg"
        out_path = mosaic_dir / out_name
        make_mosaic(chunk, out_path,
                    cols=args.cols, rows=args.rows,
                    cell_w=args.cell_w, cell_h=args.cell_h)
        log(f"[mosaic] wrote {out_path} ({len(chunk)}/{grid_n})")

    log("[done] all thumbnails and mosaics created.")

if __name__ == "__main__":
    main()
