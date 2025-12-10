#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-shot semantic scene-boundary detector (offline-friendly).
- Samples frames, encodes with OpenCLIP, runs change-point detection (ruptures PELT).
- Supports local OpenCLIP checkpoint via --pretrained-local to avoid network calls.
"""
import argparse, json, os
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import cv2
import torch
import open_clip
from PIL import Image
import ruptures as rpt

def human_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000.0)))
    hh, rem = divmod(ms, 3600_000)
    mm, rem = divmod(rem,   60_000)
    ss, ms  = divmod(rem,    1_000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

def log(s): print(s, flush=True)

@dataclass
class Args:
    video: str
    out_json: str
    out_txt: str
    fps: float
    model: str
    pretrained: str
    pretrained_local: str
    device: str
    penalty: float
    n_bkps: int
    min_gap_s: float
    smooth_win: int
    verbose: bool

def parse_args() -> Args:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-json", default="out/clip_zeroshot/results.json")
    ap.add_argument("--out-txt",  default="out/clip_zeroshot/predicted_boundaries.txt")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--model", default="ViT-L-14")
    ap.add_argument("--pretrained", default="laion2b_s32b_b82k",
                    help="HuggingFace tag (ignored if --pretrained-local is set)")
    ap.add_argument("--pretrained-local", default="",
                    help="Path to local OpenCLIP checkpoint (.pt/.bin/.safetensors). Forces offline.")
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    ap.add_argument("--penalty", type=float, default=10.0)
    ap.add_argument("--n-bkps", type=int, default=0)
    ap.add_argument("--min-gap-s", type=float, default=3.0)
    ap.add_argument("--smooth-win", type=int, default=3)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    dev = a.device if (a.device == "cuda" and torch.cuda.is_available()) else "cpu"
    return Args(
        video=a.video, out_json=a.out_json, out_txt=a.out_txt, fps=max(0.1, a.fps),
        model=a.model, pretrained=a.pretrained, pretrained_local=a.pretrained_local,
        device=dev, penalty=a.penalty, n_bkps=a.n_bkps, min_gap_s=max(0.0, a.min_gap_s),
        smooth_win=a.smooth_win, verbose=a.verbose
    )

def sample_frames(path: str, fps: float, verbose=False) -> Tuple[List[float], List[np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): raise RuntimeError(f"Failed to open {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    dur_s = (n / src_fps) if n > 0 else float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000.0
    step = 1.0 / fps
    targets = np.arange(0.0, max(0.0, dur_s), step)
    ts, frames = [], []
    for i, t in enumerate(targets):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            ok2, frame2 = cap.read()
            if not ok2: break
            t = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            frame = frame2
        ts.append(float(t))
        frames.append(frame[:, :, ::-1].copy())  # BGR -> RGB
        if verbose and i % 50 == 0:
            log(f"[sampling] {i}/{len(targets)} @ {human_ts(t)}")
    cap.release()
    return ts, frames

def load_openclip(model_name: str, pretrained: str, pretrained_local: str, device: str, verbose=False):
    if pretrained_local:
        # Force HF offline mode so nothing tries to fetch remotely
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        if verbose: log(f"[clip] loading local weights: {pretrained_local}")
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained_local, device=device
        )
    else:
        if verbose: log(f"[clip] loading {model_name} ({pretrained}) from hub on {device}")
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
    model.eval()
    return model, preprocess

def embed_frames(frames: List[np.ndarray], model, preprocess, device: str, verbose=False) -> np.ndarray:
    from PIL import Image
    feats, bs = [], 16
    with torch.no_grad():
        for i in range(0, len(frames), bs):
            pil = [Image.fromarray(img) for img in frames[i:i+bs]]
            tens = torch.stack([preprocess(im) for im in pil]).to(device)
            emb = model.encode_image(tens)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            feats.append(emb.float().cpu().numpy())
            if verbose: log(f"[clip] encoded {min(i+bs, len(frames))}/{len(frames)}")
    if not feats: return np.zeros((0, 512), dtype=np.float32)
    return np.concatenate(feats, axis=0)

def smooth_feats(X: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or X.shape[0] < 3: return X
    if win % 2 == 0: win += 1
    pad = win // 2
    Xpad = np.pad(X, ((pad, pad), (0, 0)), mode="edge")
    csum = np.cumsum(Xpad, axis=0)
    return (csum[win:] - csum[:-win]) / float(win)

def detect_changes(emb: np.ndarray, penalty: float, n_bkps: int, verbose=False) -> List[int]:
    if emb.shape[0] < 2: return []
    algo = rpt.Pelt(model="rbf").fit(emb)
    bkps = algo.predict(n_bkps=n_bkps) if n_bkps and n_bkps > 0 else algo.predict(pen=penalty)
    idxs = sorted([b-1 for b in bkps[:-1] if b > 0])
    if verbose: log(f"[ruptures] change-points: {idxs}")
    return idxs

def dedupe_by_min_gap(ts: List[float], gap: float) -> List[float]:
    if not ts: return []
    ts = sorted(ts); out = [ts[0]]
    for t in ts[1:]:
        if t - out[-1] >= gap: out.append(t)
    return out

def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_txt),  exist_ok=True)

    log(f"[input] {args.video}")
    ts, frames = sample_frames(args.video, args.fps, args.verbose)
    if not frames: raise RuntimeError("No frames sampled; bad video path/codec.")

    model, preprocess = load_openclip(args.model, args.pretrained, args.pretrained_local, args.device, args.verbose)
    emb = embed_frames(frames, model, preprocess, args.device, args.verbose)
    if args.smooth_win > 1: emb = smooth_feats(emb, args.smooth_win)

    idxs = detect_changes(emb, args.penalty, args.n_bkps, args.verbose)
    pred_times = [ts[i] for i in idxs if i < len(ts)]
    pred_times = dedupe_by_min_gap(pred_times, args.min_gap_s)

    stamps = [human_ts(t) for t in pred_times]
    with open(args.out_txt, "w") as f:
        for s in stamps: f.write(s + "\n")

    payload = {
        "video": args.video, "sample_fps": args.fps, "model": args.model,
        "pretrained": args.pretrained, "pretrained_local": args.pretrained_local,
        "device": args.device, "penalty": args.penalty, "n_bkps": args.n_bkps,
        "min_gap_s": args.min_gap_s, "smooth_win": args.smooth_win,
        "num_samples": len(ts), "pred_boundaries_sec": pred_times,
        "pred_boundaries_stamp": stamps
    }
    with open(args.out_json, "w") as f: json.dump(payload, f, indent=2)
    log(f"[done] {len(stamps)} boundaries -> {args.out_txt}")

if __name__ == "__main__":
    main()
