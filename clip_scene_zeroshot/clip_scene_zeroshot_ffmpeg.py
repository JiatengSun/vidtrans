#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-shot semantic scene-boundary detector (ffmpeg-powered sampler).
- Stage 1 (Sampling): use ffmpeg to extract frames at target FPS into a temp/output folder.
- Stage 2 (Encoding): embed frames with OpenCLIP (ViT-*), batch on GPU/CPU.
- Stage 3 (Detect): ruptures/PELT (RBF) change-point detection on embeddings.
- Output: timestamps (HH:MM:SS,mmm) + JSON (seconds + metadata).

Why this is faster: ffmpeg’s decoder is highly optimized and avoids slow per-seek reads.
"""

import argparse, os, shutil, subprocess, sys, json, math, time
from dataclasses import dataclass
from typing import List, Tuple
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import open_clip
import ruptures as rpt


# ---------- Utils ----------

def human_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000.0)))
    hh, rem = divmod(ms, 3600_000)
    mm, rem = divmod(rem,   60_000)
    ss, ms  = divmod(rem,    1_000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

def log(msg: str, verbose: bool = True):
    if verbose:
        print(msg, flush=True)

def run(cmd: list, verbose: bool = True):
    log("[cmd] " + " ".join(map(str, cmd)), verbose)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        # Show stderr snippet for easier debugging
        sys.stderr.write(res.stderr[-2000:] + "\n")
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return res

# ---------- CLI ----------

@dataclass
class Args:
    video: str
    out_json: str
    out_txt: str
    frames_dir: str
    fps: float
    model: str
    pretrained: str
    pretrained_local: str
    device: str
    penalty: float
    n_bkps: int
    min_gap_s: float
    smooth_win: int
    batch_size: int
    keep_frames: bool
    verbose: bool

def parse_args() -> Args:
    ap = argparse.ArgumentParser(description="CLIP + ruptures scene boundary detector (ffmpeg sampler)")
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--out-json", default="out/clip_zeroshot/results.json")
    ap.add_argument("--out-txt",  default="out/clip_zeroshot/predicted_boundaries.txt")
    ap.add_argument("--frames-dir", default="out/clip_zeroshot/frames", help="Where to dump frames")
    ap.add_argument("--fps", type=float, default=1.0, help="Sampling FPS (ffmpeg)")
    ap.add_argument("--model", default="ViT-L-14", help="OpenCLIP model (e.g., ViT-L-14, ViT-H-14, ViT-B-32)")
    ap.add_argument("--pretrained", default="laion2b_s32b_b82k",
                    help="Hub tag if not using --pretrained-local")
    ap.add_argument("--pretrained-local", default="",
                    help="Local weight file (.safetensors or .bin). Forces offline.")
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"], help="Inference device")
    ap.add_argument("--penalty", type=float, default=12.0, help="PELT penalty (bigger=fewer cuts)")
    ap.add_argument("--n-bkps", type=int, default=0, help="Force number of change-points (overrides penalty)")
    ap.add_argument("--min-gap-s", type=float, default=5.0, help="Minimum spacing between boundaries")
    ap.add_argument("--smooth-win", type=int, default=5, help="Temporal smoothing window (odd int)")
    ap.add_argument("--batch-size", type=int, default=16, help="CLIP batch size")
    ap.add_argument("--keep-frames", action="store_true", help="Do not delete extracted frames")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    dev = a.device if (a.device == "cuda" and torch.cuda.is_available()) else "cpu"
    return Args(
        video=a.video, out_json=a.out_json, out_txt=a.out_txt, frames_dir=a.frames_dir,
        fps=max(0.1, a.fps), model=a.model, pretrained=a.pretrained,
        pretrained_local=a.pretrained_local, device=dev, penalty=a.penalty,
        n_bkps=a.n_bkps, min_gap_s=max(0.0, a.min_gap_s), smooth_win=a.smooth_win,
        batch_size=max(1, a.batch_size), keep_frames=a.keep_frames, verbose=a.verbose
    )

# ---------- Stage 1: Sampling via ffmpeg ----------

def extract_frames_ffmpeg(video: str, frames_dir: str, fps: float, verbose: bool) -> Tuple[List[Path], List[float]]:
    """
    Use ffmpeg to dump frames at fixed FPS. Timestamps are derived as idx/fps.
    """
    out_dir = Path(frames_dir)
    if out_dir.exists():
        # Clean existing content to avoid mixing old and new frames
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # frame_%06d.jpg to keep lexical order = temporal order
    pattern = str(out_dir / "frame_%06d.jpg")

    # -hide_banner -loglevel error keeps logs clean
    # -vf fps=FPS extracts exactly FPS frames per second (deterministic sampling)
    cmd = [
        "ffmpeg", "-i", video,
        "-vf", f"fps={fps}",
        "-q:v", "2",
        "-vsync", "vfr",
        pattern,
        "-progress", "pipe:1"
    ]
    t0 = time.time()
    run(cmd, verbose)
    t1 = time.time()
    log(f"[ffmpeg] extracted frames in {t1 - t0:.2f}s", verbose)

    frame_files = sorted(out_dir.glob("frame_*.jpg"))
    timestamps = [i / fps for i in range(len(frame_files))]
    log(f"[ffmpeg] frames: {len(frame_files)} (fps={fps})", verbose)
    return frame_files, timestamps

# ---------- Stage 2: CLIP encoding ----------

def load_openclip(model_name: str, pretrained: str, pretrained_local: str, device: str, verbose: bool):
    if pretrained_local:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        log(f"[clip] loading local weights: {pretrained_local}", verbose)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained_local, device=device
        )
    else:
        log(f"[clip] loading {model_name} ({pretrained}) from hub on {device}", verbose)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
    model.eval()
    return model, preprocess

def embed_images(paths: List[Path], model, preprocess, device: str, bs: int, verbose: bool) -> np.ndarray:
    feats = []
    from PIL import Image
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), bs):
            batch = paths[i:i+bs]
            ims = [Image.open(p).convert("RGB") for p in batch]
            ten = torch.stack([preprocess(im) for im in ims]).to(device)
            emb = model.encode_image(ten)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            feats.append(emb.float().cpu().numpy())
            if verbose:
                log(f"[clip] encoded {min(i+bs, len(paths))}/{len(paths)}", verbose)
    if not feats:
        return np.zeros((0, 512), dtype=np.float32)
    X = np.concatenate(feats, axis=0)
    t1 = time.time()
    log(f"[clip] embedding time: {t1 - t0:.2f}s (bs={bs})", verbose)
    return X

def smooth_feats(X: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or X.shape[0] < 3:
        return X
    if win % 2 == 0:
        win += 1
    pad = win // 2
    Xpad = np.pad(X, ((pad, pad), (0, 0)), mode="edge")
    csum = np.cumsum(Xpad, axis=0)
    return (csum[win:] - csum[:-win]) / float(win)

# ---------- Stage 3: Change-point detection ----------

def detect_changes(emb: np.ndarray, penalty: float, n_bkps: int, verbose: bool) -> List[int]:
    if emb.shape[0] < 2:
        return []
    algo = rpt.Pelt(model="rbf").fit(emb)
    if n_bkps and n_bkps > 0:
        bkps = algo.predict(n_bkps=n_bkps)
    else:
        bkps = algo.predict(pen=penalty)
    idxs = sorted([b-1 for b in bkps[:-1] if b > 0])
    log(f"[ruptures] change-points: {idxs}", verbose)
    return idxs

def dedupe_by_min_gap(ts: List[float], gap: float) -> List[float]:
    if not ts: return []
    ts = sorted(ts); out = [ts[0]]
    for t in ts[1:]:
        if t - out[-1] >= gap:
            out.append(t)
    return out

# ---------- Main ----------

def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_txt),  exist_ok=True)

    # Stage 1: sampling via ffmpeg
    t_samp0 = time.time()
    frame_files, timestamps = extract_frames_ffmpeg(args.video, args.frames_dir, args.fps, args.verbose)
    t_samp1 = time.time()
    if not frame_files:
        raise RuntimeError("No frames extracted by ffmpeg. Check video path/codec.")

    # Stage 2: CLIP embedding
    model, preprocess = load_openclip(args.model, args.pretrained, args.pretrained_local, args.device, args.verbose)
    emb = embed_images(frame_files, model, preprocess, args.device, args.batch_size, args.verbose)
    if args.smooth_win > 1:
        emb = smooth_feats(emb, args.smooth_win)

    # Stage 3: detect boundaries
    idxs = detect_changes(emb, args.penalty, args.n_bkps, args.verbose)
    pred_times = [timestamps[i] for i in idxs if i < len(timestamps)]
    pred_times = dedupe_by_min_gap(pred_times, args.min_gap_s)

    # Output
    stamps = [human_ts(t) for t in pred_times]
    with open(args.out_txt, "w") as f:
        for s in stamps:
            f.write(s + "\n")
    payload = {
        "video": args.video,
        "sample_fps": args.fps,
        "frames_dir": args.frames_dir,
        "model": args.model,
        "pretrained": args.pretrained,
        "pretrained_local": args.pretrained_local,
        "device": args.device,
        "batch_size": args.batch_size,
        "penalty": args.penalty,
        "n_bkps": args.n_bkps,
        "min_gap_s": args.min_gap_s,
        "smooth_win": args.smooth_win,
        "num_samples": len(timestamps),
        "pred_boundaries_sec": pred_times,
        "pred_boundaries_stamp": stamps,
        "timing_sec": {
            "sampling_ffmpeg": t_samp1 - t_samp0
        }
    }
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[done] {len(stamps)} boundaries -> {args.out_txt}")
    if not args.keep_frames:
        try:
            shutil.rmtree(args.frames_dir)
            log(f"[cleanup] removed frames dir: {args.frames_dir}", args.verbose)
        except Exception as e:
            log(f"[cleanup] warning: {e}", args.verbose)

if __name__ == "__main__":
    main()
