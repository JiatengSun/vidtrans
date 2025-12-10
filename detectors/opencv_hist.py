import cv2
from typing import List
from .base import BaseDetector, Transition

class OpenCVHistDetector(BaseDetector):
    name = "opencv_hist"
    def __init__(self, hist_thresh: float = 0.6, hist_bins: int = 32):
        super().__init__(hist_thresh=hist_thresh, hist_bins=hist_bins)
        self.hist_thresh = hist_thresh; self.hist_bins = hist_bins

    def detect(self, video_path: str) -> List[Transition]:
        cap = cv2.VideoCapture(video_path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        ok, prev = cap.read()
        if not ok: cap.release(); return []
        prev = cv2.cvtColor(prev, cv2.COLOR_BGR2HSV)
        prev_h = cv2.calcHist([prev],[0,1],None,[self.hist_bins,self.hist_bins],[0,180,0,256])
        cv2.normalize(prev_h, prev_h, 0, 1, cv2.NORM_MINMAX)
        out: List[Transition] = []; idx=0
        while True:
            ok, frm = cap.read()
            if not ok: break
            idx+=1
            hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
            h = cv2.calcHist([hsv],[0,1],None,[self.hist_bins,self.hist_bins],[0,180,0,256])
            cv2.normalize(h, h, 0,1, cv2.NORM_MINMAX)
            score = cv2.compareHist(prev_h, h, cv2.HISTCMP_CHISQR)
            if score > self.hist_thresh:
                out.append(Transition(idx, idx/fps, "hard", float(score)))
            prev_h = h
        cap.release(); return out
