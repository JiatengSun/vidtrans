import json, argparse, os, subprocess
from pathlib import Path

from detectors.ffmpeg_select import FFmpegSelectDetector
from detectors.ffmpeg_scdet import FFmpegScdetDetector
from detectors.pyscenedetect_cut_fade import PySceneDetectDetector
from detectors.opencv_hist import OpenCVHistDetector
from detectors.opencv_ssim import OpenCVSSIMDetector
from detectors.opencv_brightness_fade import OpenCVBrightnessFadeDetector
from detectors.opencv_flow_motion import OpenCVFlowMotionDetector

METHODS = {
    "ffmpeg_select": FFmpegSelectDetector,
    "ffmpeg_scdet": FFmpegScdetDetector,
    "pyscenedetect": PySceneDetectDetector,
    "opencv_hist":   OpenCVHistDetector,
    "opencv_ssim":   OpenCVSSIMDetector,
    "opencv_fade":   OpenCVBrightnessFadeDetector,
    "opencv_flow":   OpenCVFlowMotionDetector,
}

def sec_to_ts(s: float) -> str:
    """Convert seconds float to HH:MM:SS.mmm string."""
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:06.3f}"

def print_stamps(res):
    for r in res:
        print(f"{sec_to_ts(r.time_sec)}\t{r.kind}\t{r.score:.3f}")

def extract_keyframes(video, times, outdir):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for i,t in enumerate(times):
        subprocess.run([
            "ffmpeg","-y","-ss", f"{t:.3f}","-i", video,"-frames:v","1",
            os.path.join(outdir, f"kf_{i:05d}_{t:.3f}.jpg")
        ], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--method", required=True, choices=METHODS.keys())
    ap.add_argument("--params", default="{}", help='JSON dict of method params')
    ap.add_argument("--dump-json", default=None)
    ap.add_argument("--print-stamps", action="store_true")
    ap.add_argument("--save-keyframes", default=None)
    args = ap.parse_args()

    params = json.loads(args.params)
    det = METHODS[args.method](**params)
    res = det.detect(args.video)

    # Decorate dataclasses with human-readable timestamp for JSON
    data = []
    for r in res:
        d = r.__dict__.copy()
        d["time_str"] = sec_to_ts(r.time_sec)
        data.append(d)

    if args.print_stamps:
        print_stamps(res)

    # Always print JSON to stdout
    print(json.dumps(data, indent=2))

    if args.dump_json:
        Path(args.dump_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump_json).write_text(json.dumps(data, indent=2), encoding="utf-8")

    if args.save_keyframes:
        extract_keyframes(args.video, [r.time_sec for r in res], args.save_keyframes)

if __name__ == "__main__":
    main()
