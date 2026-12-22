"""Per-match wall clock and best-effort process metrics (no GPU synchronization)."""
from __future__ import annotations

import functools
import sys
import threading
import time


def _compile_seconds():
    # Compilation is lazy. Time the outer Dynamo scopes, not just construction
    # of the predictor. Never import torch or clear shared counters for this.
    utils = sys.modules.get("torch._dynamo.utils")
    metrics = getattr(utils, "compilation_time_metrics", {})
    try:
        return sum(metrics.get("_compile.compile_inner", ()))
    except (AttributeError, TypeError):  # private counter differs across torch versions
        return 0.0


class MatchProfile:
    def __init__(self):
        self.start = time.perf_counter()
        self.compiled = _compile_seconds()
        self.peaks = {}
        self.stop = threading.Event()

    def sample(self):
        try:
            import psutil
            process = psutil.Process()
        except Exception:
            process = None
        while not self.stop.is_set():
            try:
                if process is not None:
                    self._peak("rss", process.memory_info().rss)
                cuda = getattr(sys.modules.get("torch"), "cuda", None)
                if cuda is not None and cuda.is_initialized():
                    self._peak("torch_vram", cuda.memory_allocated())
            except Exception:
                pass  # profiling must not require GPU access
            self.stop.wait(0.5)

    def _peak(self, key, size):
        key = f"peak.{key}_mib"
        self.peaks[key] = max(self.peaks.get(key, 0), round(size / 2**20, 1))

    def record(self, timings):
        timings.update(self.peaks)
        timings["torch.compile"] = round(max(0, _compile_seconds() - self.compiled), 2)
        timings.setdefault("core", timings.get("total", 0))
        timings["total"] = round(time.perf_counter() - self.start, 2)


def profile_match(fn):
    @functools.wraps(fn)
    async def run(job):
        profile = job.match_profile = MatchProfile()
        worker = threading.Thread(target=profile.sample, name="match-memory", daemon=True)
        try:
            worker.start()
        except RuntimeError:  # out of worker threads: still run the job
            return await fn(job)
        try:
            return await fn(job)
        finally:
            profile.stop.set()
            worker.join(timeout=0.1)
    return run
