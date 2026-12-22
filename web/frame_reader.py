"""Forward-reading video frame access (Resonance fork).

``cv2.VideoCapture.set(CAP_PROP_POS_FRAMES, n)`` re-decodes from the previous
keyframe on every call: on 60 fps 1080p match video a seek-and-read costs
~150 ms. SAM3's boundary detector asks for frames that mostly move forward a
little at a time (every 2 s of footage, every 0.5 s in the opening, plus the
frame just before each for motion), so ``ForwardReader`` grabs forward from
where it is when the target is close ahead (~0.7 ms a frame) and seeks only
when it has to go back or far ahead. Seek and sequential decode return the same
pixels (checked on 2026 match video), so callers see identical frames.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import cv2

#: Furthest ahead (in video frames) to grab instead of seeking: ~4 s of 60 fps
#: video, where grabbing still costs about one seek.
MAX_FORWARD = 240


def read_selected(cap, keep: bool):
    """Advance exactly one frame; do not materialize discarded frames as BGR."""
    if keep or not hasattr(cap, "grab"):
        return cap.read()
    return cap.grab(), None


class ForwardReader:
    """Reads frames of one video by index, decoding forward when it can."""

    def __init__(self, path: str, max_forward: int = MAX_FORWARD,
                 opener: Callable[[str], Any] = cv2.VideoCapture) -> None:
        self.path = str(path)
        self.max_forward = int(max_forward)
        self._opener = opener
        self.cap = None
        self.pos: Optional[int] = None   # index the next read() returns
        self.seeks = 0
        self.grabbed = 0

    def read(self, frame: int):
        """The decoded frame at index ``frame``, or None past the end."""
        frame = int(frame)
        if self.cap is None:
            self.cap = self._opener(self.path)
        if self.pos is None or frame < self.pos or frame - self.pos > self.max_forward:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            self.seeks += 1
            self.pos = frame
        while self.pos < frame:
            if not self.cap.grab():
                self.pos = None
                return None
            self.pos += 1
            self.grabbed += 1
        ok, img = self.cap.read()
        if not ok or img is None:
            self.pos = None
            return None
        self.pos = frame + 1
        return img

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.pos = None
