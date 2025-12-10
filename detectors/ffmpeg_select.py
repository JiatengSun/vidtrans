import re, subprocess
from typing import List
from .base import BaseDetector, Transition

class FFmpegSelectDetector(BaseDetector):
    name = "ffmpeg_select"

    def __init__(self, scene_thresh: float = 0.4):
        super().__init__(scene_thresh=scene_thresh)
        self.scene_thresh = scene_thresh

    def detect(self, video_path: str) -> List[Transition]:
        # Keep only frames where scene score > threshold; showinfo prints those frames
        cmd = [
            "ffmpeg", "-hide_banner", "-nostats", "-i", video_path,
            "-filter:v", f"select='gt(scene,{self.scene_thresh})',showinfo",
            "-f", "null", "-"
        ]
        p = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        log = p.communicate()[1]

        # Each printed line is a selected "hit". Parse pts_time (robust across builds).
        rgx = re.compile(r"n:\s*(\d+).*?pts_time:([0-9.]+)")
        out: List[Transition] = []
        for n, t in rgx.findall(log):
            out.append(Transition(frame_idx=int(n), time_sec=float(t), kind="hard", score=1.0))
        return out
