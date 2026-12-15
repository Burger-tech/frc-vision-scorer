"""Batched detector pass for selective tracking's per-frame sweep (Resonance fork).

``track_selective`` first runs the robot-detection cascade on every exported
frame, one frame at a time: an image read plus two Ultralytics calls (the
unified detector and the person model) per frame. On a big GPU those calls are
launch- and preprocessing-bound, so ``FrameBatcher`` reads the next ``batch``
frames on a thread pool and runs each model once per batch. The cascade then
gets each frame's precomputed result through ``use_precomputed`` instead of
calling the model itself.

The unified detector runs at the lowest confidence the cascade can ask for
(``min_conf``); ``take`` narrows a result to the confidence actually asked for.
NMS keeps higher-scoring boxes first, so extra low-confidence candidates never
remove a box that a higher threshold would keep. Batched inference can still
differ from single-image inference in the last float digits, so the knob that
turns this on (``phase_a_batch``) is off until an A/B shows equal tracking.
"""
from __future__ import annotations

import concurrent.futures
import threading
from typing import Any, Callable, Optional

import cv2

_local = threading.local()


def filter_conf(res: Any, conf: float) -> Any:
    """``res`` (an Ultralytics Results) keeping boxes with confidence >= conf."""
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return res
    keep = boxes.conf >= conf
    if bool(keep.all()):
        return res
    return res[keep]


class use_precomputed:
    """Context manager: while active on this thread, ``take(model, frame, ...)``
    returns the precomputed result for ``frame`` (matched by identity)."""

    def __init__(self, frame: Any, results: dict) -> None:
        self.frame = frame
        self.results = results  # id(model) -> (result, conf it was run at)

    def __enter__(self):
        self._prev = getattr(_local, "pre", None)
        _local.pre = self
        return self

    def __exit__(self, *exc):
        _local.pre = self._prev
        return False


def take(model: Any, frame: Any, conf: float) -> Optional[Any]:
    """The precomputed result of ``model`` on ``frame`` narrowed to ``conf``,
    or None when there is none (the caller runs the model itself)."""
    pre = getattr(_local, "pre", None)
    if pre is None or pre.frame is not frame:
        return None
    hit = pre.results.get(id(model))
    if hit is None:
        return None
    res, ran_at = hit
    if conf < ran_at:
        return None
    return filter_conf(res, conf)


class FrameBatcher:
    """Reads frames and runs the batched models ahead of a sequential sweep.

    ``models``: [(model, call)] where ``call(model, images) -> [result, ...]``
    and each entry's conf is ``confs[i]``. ``get(i)`` returns
    ``(image, {id(model): (result, conf)})`` for frame ``i``, running the batch
    that holds ``i`` when needed. Frames are read with ``cv2.imread``.
    """

    def __init__(self, paths: list, models: list, confs: list, batch: int = 16,
                 read_workers: int = 8, imread: Callable = cv2.imread) -> None:
        self.paths = list(paths)
        self.models = list(models)
        self.confs = list(confs)
        self.batch = max(1, int(batch))
        self._imread = imread
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, read_workers))
        self._cache: dict = {}
        self.batches = 0

    def get(self, i: int):
        if i not in self._cache:
            self._cache.clear()   # sequential sweep: drop the previous batch
            lo = i - (i % self.batch)
            idxs = list(range(lo, min(lo + self.batch, len(self.paths))))
            images = list(self._pool.map(self._imread, [self.paths[j] for j in idxs]))
            ok = [k for k, im in enumerate(images) if im is not None]
            per_model = []
            for (model, call), conf in zip(self.models, self.confs):
                outs = call(model, [images[k] for k in ok]) if ok else []
                per_model.append((model, conf, dict(zip(ok, outs))))
            for k, j in enumerate(idxs):
                res = {id(m): (outs[k], conf) for m, conf, outs in per_model if k in outs}
                self._cache[j] = (images[k], res)
            self.batches += 1
        return self._cache.get(i, (None, {}))

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self._cache.clear()


def embed_many(embedder: Any, frames_boxes: list) -> list:
    """Embeddings for [(frame, boxes)]: one call for embedders with
    ``embed_many`` (S4), else one ``embed_batch`` per frame."""
    many = getattr(embedder, "embed_many", None)
    if callable(many):
        return many(frames_boxes)
    return [embedder.embed_batch(frame, boxes) for frame, boxes in frames_boxes]
