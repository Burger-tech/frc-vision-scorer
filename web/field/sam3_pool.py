"""Keep built SAM3 predictors between jobs (Resonance fork, ``sam3_keep_models``).

Every job used to build its SAM3 predictor(s) from the checkpoint and drop them
after tracking: ~30-40 s a match on a cloud GPU, two or three copies with
``sam3_parallel_views``. On a card with room for them (>= ``MIN_TOTAL_GIB``) a
finished job hands its predictors back here and the next job takes them.

A predictor is only reused with the same build arguments (the pool key). Before
it goes back, every session it still holds (a job stopped mid-propagation) is
closed, so the next job starts from the same state a fresh build has: the
weights, plus the patches the tracker installs once per model, which are
idempotent.
"""
from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Callable, Dict, Hashable, List, Optional

#: Cards smaller than this free the predictors after tracking, as upstream does:
#: there the judge / vLLM reader needs the memory for the analysis phase.
MIN_TOTAL_GIB = 40.0
#: Predictors kept per build key (one per concurrently tracked view at most).
MAX_PER_KEY = 3


def close_sessions(predictor: Any) -> int:
    """Close every session a predictor still holds. Returns how many."""
    states = getattr(predictor, "_all_inference_states", None)
    if not isinstance(states, dict):
        return 0
    closed = 0
    for sid in list(states):
        try:
            predictor.close_session(sid)
        except Exception:
            states.pop(sid, None)
        closed += 1
    return closed


class PredictorPool:
    def __init__(self, max_per_key: int = MAX_PER_KEY,
                 close: Callable[[Any], int] = close_sessions) -> None:
        self.max_per_key = int(max_per_key)
        self._close = close
        self._free: Dict[Hashable, List[Any]] = defaultdict(list)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def take(self, key: Hashable) -> Optional[Any]:
        with self._lock:
            free = self._free.get(key)
            if free:
                self.hits += 1
                return free.pop()
            self.misses += 1
            return None

    def give(self, key: Hashable, predictor: Any) -> bool:
        """Keep ``predictor`` for the next job. False (dropped) when the key is full."""
        if predictor is None:
            return False
        try:
            self._close(predictor)
        except Exception:
            return False
        with self._lock:
            free = self._free[key]
            if len(free) >= self.max_per_key or any(p is predictor for p in free):
                return False
            free.append(predictor)
            return True

    def free_count(self, key: Optional[Hashable] = None) -> int:
        with self._lock:
            if key is not None:
                return len(self._free.get(key) or [])
            return sum(len(v) for v in self._free.values())

    def clear(self) -> None:
        with self._lock:
            self._free.clear()


#: The process-wide pool the app uses.
POOL = PredictorPool()


def pool_enabled(knob: bool, total_vram_gib: Optional[float]) -> bool:
    """``sam3_keep_models`` on a card with room for it."""
    return bool(knob) and total_vram_gib is not None and total_vram_gib >= MIN_TOTAL_GIB
