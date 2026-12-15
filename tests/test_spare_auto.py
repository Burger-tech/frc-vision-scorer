"""selective_spare_auto: the app's auto cutoff in each view's frame index."""
from types import SimpleNamespace


def _job(**cfg):
    import web.app as app_mod
    job = app_mod.InferenceJob.__new__(app_mod.InferenceJob)
    job.config = SimpleNamespace(selective_spare_auto=True, selective_spare_auto_seconds=1.0, **cfg)
    job.video_fps = 60.0
    job.match_periods = [{"label": "auto", "start_frame": 360, "end_frame": 1560},
                         {"label": "teleop", "start_frame": 1800, "end_frame": 10000}]
    # main every 6 source frames; corner every 12
    job.tracker_view_source_to_local = {
        "main": {360 + 6 * i: i for i in range(400)},
        "corner": {360 + 12 * i: i for i in range(200)},
    }
    return job


def test_cutoff_is_the_first_frame_past_auto_plus_margin():
    job = _job()
    # cutoff = 1560 + 60 = 1620: main keeps 360..1620 -> locals 0..210
    assert job._auto_exempt_local("main") == 211
    assert job._auto_exempt_local("corner") == 106


def test_off_or_unknown_is_zero():
    job = _job()
    job.config.selective_spare_auto = False
    assert job._auto_exempt_local("main") == 0
    job = _job()
    job.match_periods = []
    assert job._auto_exempt_local("main") == 0
    assert _job()._auto_exempt_local("nope") == 0
