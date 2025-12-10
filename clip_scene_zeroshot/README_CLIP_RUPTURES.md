# CLIP + Ruptures: Zero‑Shot Semantic Scene Boundary Detection

This pipeline detects **semantic scene changes** (e.g., *living room → street*) with **no training**. It uses **OpenCLIP** image embeddings and **ruptures/PELT** change‑point detection, and it works fully **offline** with a local CLIP weight file.

---

## Exact command used

```bash
python clip_scene_zeroshot.py   --video /home/haikun/sjt/vidtrans/test2.mkv   --pretrained-local ./open_clip_pytorch_model.safetensors   --fps 1.0   --penalty 12   --min-gap-s 5   --smooth-win 5   --device cuda   --verbose
```

**Outputs**
- `out/clip_zeroshot/predicted_boundaries.txt` — timestamps (`HH:MM:SS,mmm`)
- `out/clip_zeroshot/results.json` — metadata + raw seconds (`pred_boundaries_sec`)

---

## What the method does (simple)

1. Sample frames at a target FPS.
2. Encode each frame with **OpenCLIP** to get a semantic embedding.
3. Use **ruptures/PELT (RBF cost)** to find big jumps in the embedding sequence.
4. Emit timestamps where semantic shifts occur.

---

## Tuning the knobs you asked about

All five can change results; here’s how to use them without changing the pipeline.

- `--fps` (default 1.0): **Higher = finer granularity** (and more compute).  
  - Try `1.5` or `2.0` for tighter boundaries.
- `--penalty` (PELT): **Bigger = fewer cuts (more conservative)**; **Smaller = more cuts**.  
  - Sweep e.g. `8, 10, 12, 15, 18` and pick the best visually / vs GT.
- `--min-gap-s`: Enforces a **minimum spacing** between detections (debounces jitter).  
  - `5` is a good start; try `7–10` for slower‑paced content.
- `--smooth-win`: Temporal **smoothing** of embeddings (odd ints).  
  - Use `3–7`. Higher reduces noise but can slightly blur fast transitions.
- `--device` / `--verbose`: Do **not** affect quality. `cuda` accelerates inference; `verbose` just prints progress.

### Quick grid search example

```bash
for fps in 1.0 1.5 2.0; do
  for pen in 8 10 12 15; do
    python clip_scene_zeroshot.py       --video /home/haikun/sjt/vidtrans/test2.mkv       --pretrained-local ./open_clip_pytorch_model.safetensors       --fps $fps --penalty $pen --min-gap-s 5 --smooth-win 5       --device cuda       --out-json out/clip_zeroshot/scan_f${fps}_p${pen}.json       --out-txt  out/clip_zeroshot/scan_f${fps}_p${pen}.txt
  done
done
```

---

## Is **CLIP‑ViT‑L/14 laion2B‑s32B‑b82K** the best model?

It’s an **excellent default** (strong semantic embeddings at reasonable VRAM). If your GPU can handle more, larger OpenCLIP backbones can improve separation between scenes:

- **ViT‑H/14** (larger than L/14) — often better semantics; heavier VRAM/compute.
- **ViT‑g/14** (even larger context) — strongest of the common OpenCLIP variants; heaviest.
- **ViT‑B/32** (smaller) — faster and lighter; may be slightly worse semantically.

### How to switch models

1) Download the **matching weights** for the exact model name (e.g., ViT‑H/14).  
2) Run with `--model` updated and `--pretrained-local` pointing at that weight file.

**Example (ViT‑H/14):**
```bash
python clip_scene_zeroshot.py   --video /home/haikun/sjt/vidtrans/test2.mkv   --model ViT-H-14   --pretrained-local /path/to/vith14_open_clip_pytorch_model.safetensors   --fps 1.5 --penalty 12 --min-gap-s 5 --smooth-win 5 --device cuda --verbose
```

> Rule of thumb: **bigger model → better semantics** (usually), but more VRAM and time. Start with L/14; if you see borderline cases (e.g., similar indoor scenes), try H/14 or g/14.

---

## Helpful utilities

**Thumbnails for each boundary (note the comma→dot fix for ffmpeg):**
```bash
mkdir -p out/clip_zeroshot/thumbs
while IFS= read -r ts; do
  tsdot="${ts/,/.}"
  ffmpeg -hide_banner -nostats -y     -ss "$tsdot" -i /home/haikun/sjt/vidtrans/test2.mkv     -frames:v 1 "out/clip_zeroshot/thumbs/${ts//[:,]/_}.jpg"
done < out/clip_zeroshot/predicted_boundaries.txt
```

**3×3 mosaics from thumbs (pads last grid with black):**
```bash
python mosaic_3x3.py   --input-dir out/clip_zeroshot/thumbs   --output-dir out/clip_zeroshot/mosaic   --cell-w 320 --cell-h 180
```

**(Optional) Snap semantic boundaries to nearest previous shot cut** if you also have `shots.json`:
```bash
python - <<'PY'
import json, bisect
shots=sorted(json.load(open("movienet-tools/shots.json")))
pred=json.load(open("out/clip_zeroshot/results.json"))["pred_boundaries_sec"]
aligned=[]
for t in pred:
    i=bisect.bisect_right(shots, t)-1
    if i>=0: aligned.append(shots[i])
aligned=sorted(set(aligned))
def ts(s):
    ms=int(round(s*1000)); h=ms//3600000; ms%=3600000; m=ms//60000; ms%=60000; sec=ms//1000; ms%=1000
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"
open("out/clip_zeroshot/aligned.txt","w").write("\n".join(ts(x) for x in aligned)+"\n")
json.dump({"pred_boundaries_sec":aligned}, open("out/clip_zeroshot/aligned.json","w"), indent=2)
print("aligned -> out/clip_zeroshot/aligned.{txt,json}")
PY
```

---

## FAQ

- **Does `--device` change quality?** No; it only affects speed.  
- **Do I need internet?** No. Always pass `--pretrained-local` (safetensors/bin) and it runs offline.  
- **Fixed number of boundaries?** Use `--n-bkps N` to force exactly N change‑points (overrides `--penalty`).

---

## TL;DR recommendations

- Start from your working config.  
- If **too many** cuts → increase `--penalty` (e.g., 15–18) or `--min-gap-s`.  
- If **missed** cuts → raise `--fps` to 1.5–2.0 and/or reduce `--penalty` to 8–10.  
- If budget allows and semantics are subtle → try **ViT‑H/14** (or **ViT‑g/14**) with matching local weights.
