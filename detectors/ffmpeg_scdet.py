import re, subprocess
from typing import List
from .base import BaseDetector, Transition

class FFmpegScdetDetector(BaseDetector):
    name = "ffmpeg_scdet"

    def __init__(self, threshold: float = 10.0):
        super().__init__(threshold=threshold)
        self.threshold = threshold

    def detect(self, video_path: str) -> List[Transition]:
        # scdet adds per-frame score to 'scene'; select keeps only hits; showinfo prints them
        cmd = [
            "ffmpeg","-hide_banner","-nostats","-i",video_path,
            "-vf", f"scdet=threshold={self.threshold},select=gt(scene\\,0),showinfo",
            "-f","null","-"
        ]
        p = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        log = p.communicate()[1]

        rgx = re.compile(r"n:\s*(\d+).*?pts_time:([0-9.]+)")
        out: List[Transition] = []
        for n, t in rgx.findall(log):
            out.append(Transition(frame_idx=int(n), time_sec=float(t), kind="hard", score=1.0))
        return out
