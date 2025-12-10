#!/usr/bin/env python3
import argparse, os, sys, json, time, shutil, subprocess
from pathlib import Path
import numpy as np, torch, open_clip, ruptures as rpt
from PIL import Image

def human_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000.0)))
    hh, rem = divmod(ms, 3600_000)
    mm, rem = divmod(rem,   60_000)
    ss, ms  = divmod(rem,    1_000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

def log(msg, verbose): 
    if verbose: print(msg, flush=True)

def run(cmd, verbose):
    log("[cmd] " + " ".join(map(str, cmd)), verbose)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr[-2000:] + "\n")
        raise RuntimeError("Command failed")
    return res

def parse_prompts(s: str):
    if not s or not s.strip(): return [], []
    labels, weights = [], []
    for part in s.split(","):
        part = part.strip()
        if not part: continue
        if ":" in part:
            lab, w = part.rsplit(":",1)
            try: w = float(w)
            except: w = 1.0
        else:
            lab, w = part, 1.0
        labels.append(lab.strip()); weights.append(float(w))
    return labels, weights

def cosine_np(a, b):
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))

def weighted_diff(before_vec, after_vec, weights):
    w = np.asarray(weights, dtype=np.float32)
    return float(np.sum(w * np.abs(after_vec - before_vec)) / (np.sum(w) + 1e-8))

def extract_frames_ffmpeg(video, frames_dir, fps, verbose):
    out_dir = Path(frames_dir)
    if out_dir.exists(): shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "frame_%06d.jpg")
    cmd = ["ffmpeg","-hide_banner","-i",video,"-vf",f"fps={fps}","-q:v","2","-vsync","vfr",pattern,"-progress","pipe:2"]
    t0=time.time(); run(cmd, verbose); t1=time.time()
    log(f"[ffmpeg] extracted frames in {t1-t0:.2f}s", verbose)
    files = sorted(out_dir.glob("frame_*.jpg"))
    stamps = [i / fps for i in range(len(files))]
    log(f"[ffmpeg] frames: {len(files)} (fps={fps})", verbose)
    return files, stamps

def load_openclip(model_name, pretrained, pretrained_local, device, verbose):
    if pretrained_local:
        os.environ.setdefault("HF_HUB_OFFLINE","1")
        log(f"[clip] loading local weights: {pretrained_local}", verbose)
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained_local, device=device)
    else:
        log(f"[clip] loading {model_name} ({pretrained}) from hub on {device}", verbose)
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    model.eval()
    return model, preprocess

def embed_images(paths, model, preprocess, device, bs, verbose):
    feats=[]; t0=time.time()
    with torch.no_grad():
        for i in range(0,len(paths),bs):
            batch = paths[i:i+bs]
            ims = [Image.open(p).convert("RGB") for p in batch]
            ten = torch.stack([preprocess(im) for im in ims]).to(device)
            emb = model.encode_image(ten)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            feats.append(emb.float().cpu().numpy())
            if verbose: log(f"[clip] encoded {min(i+bs,len(paths))}/{len(paths)}", verbose)
    X = np.concatenate(feats, axis=0) if feats else np.zeros((0,512),dtype=np.float32)
    t1=time.time(); log(f"[clip] embedding time: {t1-t0:.2f}s", verbose)
    return X

def smooth_feats(X, win):
    if win<=1 or X.shape[0]<3: return X
    if win%2==0: win+=1
    pad=win//2
    Xpad=np.pad(X,((pad,pad),(0,0)),mode="edge")
    csum=np.cumsum(Xpad,axis=0)
    return (csum[win:]-csum[:-win])/float(win)

def detect_changes(emb, penalty, n_bkps, verbose):
    if emb.shape[0]<2: return []
    algo=rpt.Pelt(model="rbf").fit(emb)
    bkps = algo.predict(n_bkps=n_bkps) if (n_bkps and n_bkps>0) else algo.predict(pen=penalty)
    idxs = sorted([b-1 for b in bkps[:-1] if b>0])
    log(f"[ruptures] change-points: {idxs}", verbose)
    return idxs

def dedupe_by_min_gap(ts, gap):
    if not ts: return []
    ts=sorted(ts); out=[ts[0]]
    for t in ts[1:]:
        if t-out[-1] >= gap: out.append(t)
    return out

def main():
    ap=argparse.ArgumentParser(description="CLIP + ruptures with prompt-weighted gating.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-json", default="out/clip_zeroshot/results.json")
    ap.add_argument("--out-txt",  default="out/clip_zeroshot/predicted_boundaries.txt")
    ap.add_argument("--frames-dir", default="out/clip_zeroshot/frames")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--model", default="ViT-L-14")
    ap.add_argument("--pretrained", default="laion2b_s32b_b82k")
    ap.add_argument("--pretrained-local", default="")
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    ap.add_argument("--penalty", type=float, default=12.0)
    ap.add_argument("--n-bkps", type=int, default=0)
    ap.add_argument("--min-gap-s", type=float, default=6.0)
    ap.add_argument("--smooth-win", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--prompts", default="", help="Comma-separated 'label:weight' list")
    ap.add_argument("--prompt-file", default="", help="JSON file with {label: weight}")
    ap.add_argument("--alpha", type=float, default=0.7, help="Blend: alpha*(1-cos) + (1-alpha)*Δtext")
    ap.add_argument("--text-win", type=int, default=2, help="Frames per side for prompt-change window")
    ap.add_argument("--min-text-gap", type=float, default=0.0, help="Ignore Δtext below this")
    args=ap.parse_args()
    dev = args.device if (args.device=="cuda" and torch.cuda.is_available()) else "cpu"
    args.device = dev

    os.makedirs(Path(args.out_json).parent, exist_ok=True)
    os.makedirs(Path(args.out_txt).parent,  exist_ok=True)

    files, timestamps = extract_frames_ffmpeg(args.video, args.frames_dir, max(0.1,args.fps), args.verbose)
    if not files: raise RuntimeError("No frames extracted.")

    model, preprocess = load_openclip(args.model, args.pretrained, args.pretrained_local, args.device, args.verbose)
    emb = embed_images(files, model, preprocess, args.device, max(1,args.batch_size), args.verbose)
    if args.smooth_win>1: emb = smooth_feats(emb, args.smooth_win)

    idxs = detect_changes(emb, args.penalty, args.n_bkps, args.verbose)

    labels, weights = [], []
    if args.prompt_file:
        try:
            mp = json.loads(Path(args.prompt_file).read_text())
            labels = list(mp.keys()); weights = [float(mp[k]) for k in labels]
        except Exception as e:
            print(f"[warn] failed to read prompt-file: {e}")
    if not labels and args.prompts:
        labels, weights = parse_prompts(args.prompts)

    if labels:
        from open_clip import get_tokenizer
        tokenizer = get_tokenizer(args.model)
        toks = tokenizer(labels).to(args.device)
        with torch.no_grad():
            text_mat = model.encode_text(toks)
            text_mat = text_mat / text_mat.norm(dim=-1, keepdim=True)
        win = max(1, int(args.text_win))
        scored = []
        N = emb.shape[0]
        for i in idxs:
            l0 = max(0, i-win); l1 = max(0, i-1)
            r0 = min(N-1, i+1); r1 = min(N-1, i+win)
            if l1<l0 or r1<r0: continue
            left  = emb[l0:l1+1].mean(axis=0)
            right = emb[r0:r1+1].mean(axis=0)
            cgap = 1.0 - cosine_np(left, right)
            lt = torch.tensor(left,  device=args.device).unsqueeze(0)
            rt = torch.tensor(right, device=args.device).unsqueeze(0)
            lt = lt / (lt.norm(dim=-1, keepdim=True) + 1e-8)
            rt = rt / (rt.norm(dim=-1, keepdim=True) + 1e-8)
            with torch.no_grad():
                lsim = (lt @ text_mat.T)[0].cpu().numpy()
                rsim = (rt @ text_mat.T)[0].cpu().numpy()
            tgap = weighted_diff(lsim, rsim, weights)
            score = args.alpha * cgap + (1.0 - args.alpha) * max(0.0, tgap - args.min_text_gap)
            scored.append((i, score))
        if scored:
            vals = np.array([s for _,s in scored], dtype=np.float32)
            med = float(np.median(vals)); mad = float(np.median(np.abs(vals-med)))
            tau = max(0.05, min(0.35, med + 1.5*mad))
            if args.verbose:
                print(f"[prompts] labels={labels}")
                print(f"[prompts] alpha={args.alpha} text_win={win} min_text_gap={args.min_text_gap} -> tau={tau:.3f}")
            idxs = [i for (i,s) in scored if s >= tau]

    pred_times = [timestamps[i] for i in idxs if i < len(timestamps)]
    pred_times = dedupe_by_min_gap(pred_times, max(0.0,args.min_gap_s))
    stamps=[human_ts(t) for t in pred_times]
    Path(args.out_txt).write_text("\n".join(stamps)+"\n")
    payload = {"video": args.video, "sample_fps": args.fps, "frames_dir": args.frames_dir,
               "model": args.model, "pretrained": args.pretrained, "pretrained_local": args.pretrained_local,
               "device": args.device, "batch_size": args.batch_size, "penalty": args.penalty,
               "n_bkps": args.n_bkps, "min_gap_s": args.min_gap_s, "smooth_win": args.smooth_win,
               "num_samples": len(timestamps), "pred_boundaries_sec": pred_times, "pred_boundaries_stamp": stamps}
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(f"[done] {len(stamps)} boundaries -> {args.out_txt}")
    if not args.keep_frames:
        try:
            shutil.rmtree(args.frames_dir)
            log(f"[cleanup] removed frames dir: {args.frames_dir}", args.verbose)
        except Exception as e:
            log(f"[cleanup] warning: {e}", args.verbose)

if __name__ == "__main__":
    main()
