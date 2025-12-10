import cv2, numpy as np
from typing import List
from .base import BaseDetector, Transition

class OpenCVFlowMotionDetector(BaseDetector):
    name = "opencv_flow_motion"
    def __init__(self, mag_thresh: float = 8.0, pct_thresh: float = 0.2):
        super().__init__(mag_thresh=mag_thresh, pct_thresh=pct_thresh)
        self.mag_thresh = mag_thresh; self.pct_thresh = pct_thresh

    def detect(self, video_path: str) -> List[Transition]:
        cap = cv2.VideoCapture(video_path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        ok, prev = cap.read()
        if not ok: cap.release(); return []
        prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        out: List[Transition]=[]; idx=0
        while True:
            ok, frm = cap.read()
            if not ok: break
            idx+=1
            g = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[...,0], flow[...,1])
            pct = float((mag > self.mag_thresh).mean())
            if pct > self.pct_thresh:
                out.append(Transition(idx, idx/fps, "motion", pct, {"mag_thresh": self.mag_thresh}))
            prev = g
        cap.release(); return out
