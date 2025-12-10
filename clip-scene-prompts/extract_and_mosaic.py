#!/usr/bin/env python3
import argparse, subprocess
from pathlib import Path
from PIL import Image

def parse_time(ts): return ts.replace(",", ".")

def extract_thumbs(video, timestamps, thumbs_dir, ffmpeg="ffmpeg"):
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for ts in timestamps:
        tsdot = parse_time(ts)
        fname = ts.replace(":", "_").replace(",", "_") + ".jpg"
        outp = thumbs_dir / fname
        cmd = [ffmpeg, "-hide_banner","-nostats","-y","-ss", tsdot, "-i", str(video), "-frames:v","1", str(outp)]
        subprocess.run(cmd, check=True)
        thumbs.append(outp)
    return thumbs

def letterbox(im: Image.Image, cell_w: int, cell_h: int, bg=(0,0,0)) -> Image.Image:
    w,h = im.size
    if w==0 or h==0: return Image.new("RGB",(cell_w,cell_h),bg)
    s = min(cell_w/w, cell_h/h)
    nw, nh = max(1,int(w*s)), max(1,int(h*s))
    imr = im.resize((nw,nh), Image.LANCZOS)
    canvas = Image.new("RGB",(cell_w,cell_h),bg)
    x,y = (cell_w-nw)//2, (cell_h-nh)//2
    canvas.paste(imr,(x,y))
    return canvas

def make_mosaics(thumbs, mosaic_dir, cols=3, rows=3, cell_w=320, cell_h=180):
    mosaic_dir.mkdir(parents=True, exist_ok=True)
    pages = [thumbs[i:i+cols*rows] for i in range(0, len(thumbs), cols*rows)]
    mosaics = []
    for idx, page in enumerate(pages,1):
        canvas = Image.new("RGB",(cols*cell_w,rows*cell_h),(0,0,0))
        for j,imgp in enumerate(page):
            r,c = divmod(j,cols)
            try:
                tile = letterbox(Image.open(imgp).convert("RGB"), cell_w, cell_h)
            except Exception:
                tile = Image.new("RGB",(cell_w,cell_h),(0,0,0))
            canvas.paste(tile,(c*cell_w,r*cell_h))
        outp = mosaic_dir / f"mosaic_{idx:03d}.jpg"
        canvas.save(outp, quality=90)
        mosaics.append(outp)
    return mosaics

def main():
    ap = argparse.ArgumentParser(description="Extract thumbs and build 3x3 mosaics.")
    ap.add_argument("--video",required=True)
    ap.add_argument("--timestamps",required=True)
    ap.add_argument("--thumbs-dir",default="out/clip_zeroshot/thumbs")
    ap.add_argument("--mosaic-dir",default="out/clip_zeroshot/mosaic")
    ap.add_argument("--cols",type=int,default=3)
    ap.add_argument("--rows",type=int,default=3)
    ap.add_argument("--cell-w",type=int,default=320)
    ap.add_argument("--cell-h",type=int,default=180)
    ap.add_argument("--ffmpeg",default="ffmpeg")
    args = ap.parse_args()

    ts = [x.strip() for x in open(args.timestamps).read().splitlines() if x.strip()]
    thumbs = extract_thumbs(Path(args.video), ts, Path(args.thumbs_dir), ffmpeg=args.ffmpeg)
    make_mosaics(thumbs, Path(args.mosaic_dir), args.cols,args.rows,args.cell_w,args.cell_h)
    print("[done] thumbnails + mosaics created.")

if __name__=="__main__":
    main()
