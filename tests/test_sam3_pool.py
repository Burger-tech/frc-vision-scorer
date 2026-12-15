"""web/field/sam3_pool.py and the app's use of it (sam3_keep_models)."""
from types import SimpleNamespace

from web.field import sam3_pool


class FakePredictor:
    def __init__(self):
        self._all_inference_states = {"a": {}, "b": {}}
        self.closed = []

    def close_session(self, sid):
        self.closed.append(sid)
        self._all_inference_states.pop(sid)


def test_a_returned_predictor_is_reused_with_its_sessions_closed():
    pool = sam3_pool.PredictorPool()
    p = FakePredictor()
    assert pool.take("k") is None
    assert pool.give("k", p)
    assert p.closed == ["a", "b"] and p._all_inference_states == {}
    assert pool.free_count() == 1 and pool.free_count("other") == 0
    assert pool.take("other") is None
    assert pool.take("k") is p
    assert pool.take("k") is None
    assert (pool.hits, pool.misses) == (1, 3)


def test_the_pool_is_bounded_and_never_holds_one_predictor_twice():
    pool = sam3_pool.PredictorPool(max_per_key=2)
    a, b, c = FakePredictor(), FakePredictor(), FakePredictor()
    assert pool.give("k", a) and not pool.give("k", a)
    assert pool.give("k", b) and not pool.give("k", c)
    assert pool.free_count("k") == 2
    assert not pool.give("k", None)


def test_a_session_that_wont_close_is_dropped_from_the_predictor():
    p = FakePredictor()
    p.close_session = lambda sid: (_ for _ in ()).throw(RuntimeError("gone"))
    assert sam3_pool.close_sessions(p) == 2
    assert p._all_inference_states == {}


def test_only_on_big_cards_with_the_knob_on():
    assert sam3_pool.pool_enabled(True, 48.0)
    assert not sam3_pool.pool_enabled(True, 24.0)
    assert not sam3_pool.pool_enabled(False, 80.0)
    assert not sam3_pool.pool_enabled(True, None)


def test_the_app_hands_trackers_back_and_skips_the_rest():
    import web.app as app_mod
    job = app_mod.InferenceJob.__new__(app_mod.InferenceJob)
    calls = []
    kept = SimpleNamespace(return_to_pool=lambda: calls.append("kept") or True)
    broken = SimpleNamespace(return_to_pool=lambda: (_ for _ in ()).throw(RuntimeError("x")))
    job._return_sam_trackers([kept, broken, object(), None])
    assert calls == ["kept"]


def test_the_app_uses_no_pool_with_the_knob_off_or_off_gpu():
    import web.app as app_mod
    job = app_mod.InferenceJob.__new__(app_mod.InferenceJob)
    job.config = SimpleNamespace(sam3_keep_models=False)
    assert job._sam3_pool("cuda") is None
    job.config = SimpleNamespace(sam3_keep_models=True)
    assert job._sam3_pool("cpu") is None
