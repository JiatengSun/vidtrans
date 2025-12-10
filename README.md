# Video Transition Detection Test Suite

This repo contains multiple open-source methods to detect transition keyframes in videos (scene cuts, fades, dissolves, etc.).
The goal is to test and compare methods before deciding which ones to integrate into your main API.

Repo Layout
-----------
video-transitions-test/
  detectors/                   # All detection methods (modular)
    base.py                     # Shared Transition class & tag normalization
    ffmpeg_select.py            # FFmpeg select filter (scene score)
    ffmpeg_scdet.py             # FFmpeg scdet filter
    pyscenedetect_cut_fade.py   # PySceneDetect (hard cuts + fades)
    opencv_hist.py              # Histogram delta (hard cuts)
    opencv_ssim.py              # SSIM delta (perceptual cuts)
    opencv_brightness_fade.py   # Brightness slope (fade in/out)
    opencv_flow_motion.py       # Optical flow spikes (motion transitions)
  test_method.py                # Run one method, print results, save keyframes
  eval_transitions.py           # Compare predictions vs ground truth

What Each Script Does
---------------------
- base.py: Transition class, BaseDetector interface, tag normalization.
- ffmpeg_select.py: Uses ffmpeg select filter to detect hard cuts.
- ffmpeg_scdet.py: Uses ffmpeg scdet filter to detect scene changes.
- pyscenedetect_cut_fade.py: Uses PySceneDetect to detect cuts and fades.
- opencv_hist.py: Hard cuts via histogram differences.
- opencv_ssim.py: Hard cuts via SSIM drop.
- opencv_brightness_fade.py: Fades via brightness slope.
- opencv_flow_motion.py: Motion transitions via optical flow spikes.
- test_method.py: Run one detector, print timestamps, save results.
- eval_transitions.py: Compare results vs ground truth, compute metrics.

Workflow
--------
1. Create ground_truth.txt with timestamps (and optional tags).
   Example:
     00:00:12.840,hard
     00:00:23.100,fade-out
     37.25,dissolve

2. Run a detector:
   python test_method.py --video input.mp4 --method ffmpeg_select --params '{"scene_thresh":0.42}' --print-stamps --dump-json out/select.json

3. Evaluate:
   python eval_transitions.py --gt ground_truth.txt --pred out/select.json --tol-sec 0.5

Notes
-----
- Canonical tags: hard, fade-in, fade-out, fade, dissolve, motion, wipe, unknown
- Ground truth tags optional; if missing, only timing is checked.
- Default tolerance ±0.5s for evaluation.
