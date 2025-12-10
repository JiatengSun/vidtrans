from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

# Canonical tag set
CANON_TAGS = {
    "hard","fade-in","fade-out","fade","dissolve","motion","wipe","unknown"
}

# Synonym map (lowercased)
TAG_SYNONYMS = {
    "cut":"hard",
    "soft":"dissolve",
    "gradual":"dissolve",
    "fadein":"fade-in",
    "fadeout":"fade-out",
    "fadin":"fade-in",
    "fadout":"fade-out",
}

def canon_tag(tag: Optional[str]) -> str:
    if not tag:
        return "unknown"
    t = tag.strip().lower()
    t = TAG_SYNONYMS.get(t, t)
    return t if t in CANON_TAGS else "unknown"

@dataclass
class Transition:
    frame_idx: int
    time_sec: float
    kind: str         # one of CANON_TAGS
    score: float
    meta: Dict[str, Any] | None = None

    def __post_init__(self):
        self.kind = canon_tag(self.kind)

class BaseDetector(ABC):
    name: str
    def __init__(self, **kwargs): self.kwargs = kwargs
    @abstractmethod
    def detect(self, video_path: str) -> List[Transition]: ...
