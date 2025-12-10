import cv2, numpy as np
from collections import deque
from typing import List
from .base import BaseDetector, Transition

class OpenCVBrightnessFadeDetector(BaseDetector):
    name = "opencv_brightness_fade"
    def __init__(self, window: int = 12, slope_thresh: float = 2.0):
        super().__init__(window=window, slope_thresh=slope_thresh)
        self.window = window; self.slope_thresh = slope_thresh

    def detect(self, video_path: str) -> List[Transition]:
        cap = cv2.VideoCapture(video_path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        q = deque(maxlen=self.window); idx=0; out: List[Transition]=[]
        while True:
            ok, frm = cap.read()
            if not ok: break
            idx+=1
            g = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            m = float(g.mean())
            q.append(m)
            if len(q)==self.window:
                y = np.array(q, dtype=np.float32)
                x = np.arange(len(y), dtype=np.float32)
                slope = float(np.polyfit(x, y, 1)[0])
                if abs(slope) > self.slope_thresh:
                    kind = "fade-in" if slope > 0 else "fade-out"
                    out.append(Transition(idx, idx/fps, kind, abs(slope)))
        cap.release(); return out
