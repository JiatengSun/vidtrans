import time
import cv2
from typing import List, Optional
from skimage.metrics import structural_similarity as ssim
from .base import BaseDetector, Transition

class OpenCVSSIMDetector(BaseDetector):
    """
    SSIM-based hard-cut detector with optional verbosity and speed-ups.

    Params (pass via --params JSON):
      - ssim_drop: float = 0.35       # trigger when (1 - SSIM) > ssim_drop
      - verbose: bool = False         # print progress info
      - log_every: int = 200          # log every N processed frames
      - stride: int = 1               # compute SSIM every N frames (>=1)
      - resize_w: int = 0             # downscale width before SSIM (0 = no resize)
    """
    name = "opencv_ssim"

    def __init__(
        self,
        ssim_drop: float = 0.35,
        verbose: bool = False,
        log_every: int = 200,
        stride: int = 1,
        resize_w: int = 0,
    ):
        super().__init__(
            ssim_drop=ssim_drop,
            verbose=verbose,
            log_every=log_every,
            stride=stride,
            resize_w=resize_w,
        )
        self.ssim_drop = ssim_drop
        self.verbose = verbose
        self.log_every = max(1, int(log_every))
        self.stride = max(1, int(stride))
        self.resize_w = int(resize_w)

    def _to_gray(self, bgr, resize_w: int) -> cv2.Mat:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if resize_w and g.shape[1] > resize_w:
            h, w = g.shape[:2]
            new_h = int(h * (resize_w / float(w)))
            g = cv2.resize(g, (resize_w, new_h), interpolation=cv2.INTER_AREA)
        return g

    def detect(self, video_path: str) -> List[Transition]:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ok, first = cap.read()
        if not ok:
            if self.verbose:
                print("[opencv_ssim] Could not read first frame.", flush=True)
            cap.release()
            return []

        prev = self._to_gray(first, self.resize_w)

        out: List[Transition] = []
        idx = 0                  # frame index from cv2 reads (0-based for first read after 'first')
        processed = 0            # how many frames we actually computed SSIM on
        last_drop: Optional[float] = None

        start = time.time()
        last_log_t = start

        if self.verbose:
            print(
                f"[opencv_ssim] Start"
                f" | fps≈{fps:.2f}"
                f" | total_frames={total_frames if total_frames>0 else 'unknown'}"
                f" | stride={self.stride}"
                f" | resize_w={self.resize_w}"
                f" | ssim_drop>{self.ssim_drop}",
                flush=True
            )

        try:
            while True:
                ok, frm = cap.read()
                if not ok:
                    break
                idx += 1

                # Only compute every Nth frame (stride). Build a virtual stream of processed frames.
                if (idx % self.stride) != 0:
                    continue

                g = self._to_gray(frm, self.resize_w)
                val, _ = ssim(prev, g, full=True)
                drop = 1.0 - float(val)
                last_drop = drop
                processed += 1

                if drop > self.ssim_drop:
                    # Approximate time using original fps and actual frame idx.
                    t_sec = idx / fps
                    out.append(Transition(idx, t_sec, "hard", drop))

                prev = g

                # Verbose logging
                if self.verbose and (processed % self.log_every == 0):
                    now = time.time()
                    elapsed = now - start
                    proc_fps = processed / elapsed if elapsed > 0 else 0.0
                    # Rough ETA if total_frames is known
                    eta = ""
                    if total_frames > 0:
                        # processed frames correspond to idx/stride frames traversed
                        remaining_frames = max(total_frames - idx, 0)
                        # convert remaining *fraction* to remaining processed steps
                        remaining_steps = remaining_frames / self.stride
                        rem_sec = remaining_steps / proc_fps if proc_fps > 0 else 0.0
                        eta = f" | eta≈{rem_sec:6.1f}s"
                    print(
                        f"[opencv_ssim] processed={processed:7d}"
                        f" | idx={idx:7d}"
                        f" | t={idx/fps:8.3f}s"
                        f" | drop={last_drop:0.3f}"
                        f" | speed≈{proc_fps:5.1f} proc_fps{eta}",
                        flush=True
                    )

        except KeyboardInterrupt:
            if self.verbose:
                print("[opencv_ssim] Interrupted by user.", flush=True)

        finally:
            cap.release()

        if self.verbose:
            elapsed = time.time() - start
            proc_fps = processed / elapsed if elapsed > 0 else 0.0
            print(
                f"[opencv_ssim] Done."
                f" processed={processed} hits={len(out)}"
                f" | wall={elapsed:0.2f}s | speed≈{proc_fps:0.1f} proc_fps",
                flush=True
            )

        return out
