# detectors/pyscenedetect_cut_fade.py
from typing import List
from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector, AdaptiveDetector
from .base import BaseDetector, Transition

class PySceneDetectDetector(BaseDetector):
    name = "pyscenedetect"

    def __init__(
        self,
        content_thresh: float = 27.0,
        min_scene_len: int = 15,
        fade_luma_thresh: int = 12,
        fade_min_dur: int = 15,
    ):
        super().__init__(
            content_thresh=content_thresh,
            min_scene_len=min_scene_len,
            fade_luma_thresh=fade_luma_thresh,
            fade_min_dur=fade_min_dur,
        )
        self.content_thresh = content_thresh
        self.min_scene_len = min_scene_len
        self.fade_luma_thresh = fade_luma_thresh
        self.fade_min_dur = fade_min_dur

    def detect(self, video_path: str) -> List[Transition]:
        # open_video is the new API replacing VideoManager
        video = open_video(video_path)
        sm = SceneManager()

        # ContentDetector handles hard cuts
        sm.add_detector(ContentDetector(threshold=self.content_thresh, min_scene_len=self.min_scene_len))

        # AdaptiveDetector handles gradual fades/dissolves
        sm.add_detector(AdaptiveDetector(adaptive_threshold=self.fade_luma_thresh, min_scene_len=self.fade_min_dur))

        sm.detect_scenes(video)

        fps = video.frame_rate
        out: List[Transition] = []
        for i, (start, end) in enumerate(sm.get_scene_list()):
            if i == 0:
                continue
            f = start.get_frames()
            t = f / fps
            out.append(Transition(f, t, "hard", 1.0, {"src": "pyscenedetect"}))
        return out
