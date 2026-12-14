"""Threaded resize + JPEG write for the SAM3 frame export (Resonance fork).

The export used to decode, resize and write every view's crop one at a time on
the job's thread. cv2.resize and cv2.imwrite release the GIL, so a small pool
does them while the job's thread keeps decoding. The files are the same byte
for byte; only the order they're written in changes, and ``close()`` waits for
every write, so SAM never reads a missing frame.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

JPEG_QUALITY = 95


def write_frame(crop: np.ndarray, size: Tuple[int, int], path: str) -> None:
    """The export's one frame: INTER_AREA resize to ``size`` (w, h), JPEG at quality 95."""
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


class FrameExporter:
    """``workers`` <= 1 writes inline (upstream's behaviour). A write that fails
    calls ``on_error(label, exc)`` and never raises."""

    def __init__(self, workers: int, on_error: Callable[[str, Exception], None],
                 max_pending_per_worker: int = 4) -> None:
        self.workers = int(workers)
        self.on_error = on_error
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="frame-export")
            if self.workers > 1 else None)
        self._pending: List[Future] = []
        self._max_pending = max(1, self.workers * max_pending_per_worker)

    def _write(self, crop: np.ndarray, size: Tuple[int, int], path: str, label: str) -> None:
        try:
            write_frame(crop, size, path)
        except Exception as e:
            self.on_error(label, e)

    def submit(self, crop: np.ndarray, size: Tuple[int, int], path: str, label: str) -> None:
        if self._pool is None:
            self._write(crop, size, path, label)
            return
        self._pending.append(self._pool.submit(self._write, crop, size, path, label))
        self._drain(self._max_pending)   # bounded: a few frames of crops in flight

    def _drain(self, keep: int = 0) -> None:
        while len(self._pending) > keep:
            self._pending.pop(0).result()

    def close(self) -> None:
        """Wait for every write, then stop the pool. Safe to call twice."""
        self._drain()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
