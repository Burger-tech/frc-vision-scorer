"""Per-step SAM3 tracking timings (Resonance fork)."""
from types import SimpleNamespace

from web.field.mask_tracker import timed_fn
from web.field.sam3_tracker import Sam3PredictorAdapter, _TimedPredictor


class _Inner:
    model = "the model"

    def handle_request(self, request):
        return {"ok": request["type"]}

    def handle_stream_request(self, request):
        yield from (1, 2, 3)


def test_requests_and_streams_are_timed_by_type():
    stage = {}
    p = _TimedPredictor(_Inner(), stage)
    assert p.handle_request({"type": "start_session"}) == {"ok": "start_session"}
    assert list(p.handle_stream_request({"type": "propagate_in_video"})) == [1, 2, 3]
    assert set(stage) == {"req.start_session", "stream.propagate_in_video"}
    assert all(v >= 0 for v in stage.values())
    assert p.model == "the model"  # everything else passes through


def test_the_adapter_hands_its_seconds_over_once():
    a = Sam3PredictorAdapter(_Inner())
    a._predictor.handle_request({"type": "add_prompt"})
    got = a.take_stage_seconds()
    assert list(got) == ["req.add_prompt"]
    assert a.take_stage_seconds() == {}


def test_timed_fn_keeps_results_and_errors():
    stage = {}
    assert timed_fn(None, stage, "detect") is None
    f = timed_fn(lambda a, b=0: a + b, stage, "detect")
    assert f(1, b=2) == 3
    boom = timed_fn(lambda: 1 / 0, stage, "detect")
    try:
        boom()
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("the error should pass through")
    assert "detect" in stage


def test_the_app_records_steps_and_the_rest():
    import web.app as app_mod
    job = app_mod.InferenceJob.__new__(app_mod.InferenceJob)
    job.timings = {}
    job.tracker_tag = "SAM3"
    adapter = SimpleNamespace(take_stage_seconds=lambda: {"stream.propagate_in_video": 6.0})
    tracker = SimpleNamespace(_predictor=adapter)
    tracker.stage_s = {"detect": 2.0}
    job._record_tracker_stages(tracker, "main", 10.0)
    assert job.timings == {"sam3.detect": 2.0, "sam3.stream.propagate_in_video": 6.0,
                           "sam3.rest": 2.0}
    assert tracker.stage_s == {}
    # a tracker without the hooks records nothing
    assert job._record_tracker_stages(SimpleNamespace(), "main", 1.0) == {}


def test_lead_in_is_the_wait_before_sam3s_first_request():
    import time
    a = Sam3PredictorAdapter(_Inner())
    t0 = time.perf_counter()
    a._predictor.handle_request({"type": "start_session"})
    got = a.take_stage_seconds(since=t0)
    assert got["lead_in"] >= 0 and "req.start_session" in got
    # handed over once, then measured afresh
    assert a.take_stage_seconds(since=time.perf_counter()) == {}


def test_the_app_does_not_count_lead_in_twice():
    import web.app as app_mod
    job = app_mod.InferenceJob.__new__(app_mod.InferenceJob)
    job.timings = {}
    job.tracker_tag = "SAM3"
    adapter = SimpleNamespace(take_stage_seconds=lambda since=None: {"lead_in": 4.0, "req.x": 1.0})
    job._record_tracker_stages(SimpleNamespace(_predictor=adapter), "main", 10.0, since=0.0)
    assert job.timings["sam3.rest"] == 9.0 and job.timings["sam3.lead_in"] == 4.0
