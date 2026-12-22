"""CPU regressions for the Resonance profile. No GPU, network or match video needed."""
import asyncio
from itertools import combinations
from types import SimpleNamespace
from threading import Event

import cv2
import numpy as np
import pytest

from web.analysis_prefetch import AnalysisPrefetcher, MISS
from web.batch_detect import AdaptiveBatch, DetectionFailure, FrameBatcher, embed_views
from web.field.mask_tracker import mask_to_box
from web.field.selective_prop import _MaskStats, _pixel_iou
from web.frame_export import FrameExporter, validate_export
from web.frame_reader import read_selected
from web.job_config import JobConfig
from web.match_profile import profile_match


def test_backoff_retries_only_unprocessed_images_and_remembers_limit():
    sizes = []
    def model(images):
        sizes.append(len(images))
        if len(images) > 4:
            raise RuntimeError("HIP out of memory")
        return images
    batches = AdaptiveBatch(16)
    assert batches.run(list(range(19)), model) == list(range(19))
    assert sizes == [16, 8, 4, 4, 4, 4, 3]
    sizes.clear()
    assert batches.run(list(range(7)), model) == list(range(7))
    assert sizes == [4, 3]
    with pytest.raises(DetectionFailure):
        batches.run([0, 1], lambda ims: [])


def test_prefetch_one_block_while_detector_runs():
    next_ready = Event()
    def read(i):
        if i == 2:
            next_ready.set()
        return i
    def predict(_, images):
        assert next_ready.wait(2)
        return images
    model = object()
    b = FrameBatcher(range(5), [(model, predict)], [0.1], batch=2, imread=read)
    try:
        assert [b.get(i)[1][id(model)][0] for i in range(5)] == list(range(5))
    finally:
        b.close()


def test_write_retry_and_gap_guard(tmp_path, monkeypatch):
    real = cv2.imwrite
    calls = []
    def write(path, *args):
        calls.append(path)
        return len(calls) > 1 and real(path, *args)
    monkeypatch.setattr(cv2, "imwrite", write)
    exporter = FrameExporter(2, lambda *_: None)
    img = np.zeros((5, 5, 3), np.uint8)
    exporter.submit(img, (4, 4), str(tmp_path / "00000.jpg"), "0")
    exporter.close()
    assert len(calls) == 2 and not exporter.failed
    validate_export(tmp_path, 1)
    (tmp_path / "00002.jpg").write_bytes(b"later")
    with pytest.raises(OSError, match="00001.jpg"):
        validate_export(tmp_path, 2)
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    errors = []
    exporter = FrameExporter(1, lambda label, exc: errors.append((label, exc)))
    exporter.submit(img, (4, 4), str(tmp_path / "00001.jpg"), "1")
    exporter.close()
    assert exporter.failed and errors[0][0] == "1" and isinstance(errors[0][1], OSError)


def test_skipped_frames_preserve_positions_and_eof():
    source = iter(range(12))
    reads = []
    def read():
        reads.append(next(source))
        return True, reads[-1]
    cap = SimpleNamespace(read=read, grab=lambda: next(source, None) is not None)
    for i in range(12):
        keep = i in (0, 3, 4, 9)
        assert read_selected(cap, keep) == (True, i if keep else None)
    assert reads == [0, 3, 4, 9]
    assert read_selected(cap, False) == (False, None)


def test_exact_mask_geometry_including_noncontiguous_views():
    rng = np.random.default_rng(9068)
    masks = [np.eye(32, dtype=bool), np.ones((32, 32), bool)]
    assert mask_to_box(np.zeros((32, 32), bool)) is None
    for x in range(0, 32, 3):
        mask = np.zeros((32, 64), bool)
        mask[5:18, x:x + 8] = rng.random((13, 8)) > 0.5
        masks.append(mask[:, ::2])
    stats = []
    for m in masks:
        y, x = np.nonzero(m)
        assert mask_to_box(m) == (x.min(), y.min(), x.max() + 1, y.max() + 1)
        stats.append(_MaskStats(m, mask_to_box(m), int(m.sum())))
    for a, b in combinations(stats, 2):
        assert _pixel_iou(a, b) == (a.mask & b.mask).sum() / (a.mask | b.mask).sum()


def test_prefetch_matches_scalar_across_camera_boundaries_and_partial_blocks():
    calls = []
    def predict(images):
        assert len({im.shape for im in images}) == 1
        calls.append(len(images))
        return [int(im[0, 0]) for im in images]
    pf = AnalysisPrefetcher(
        lambda: ((i, np.full((4, 5), i)) for i in range(5)),
        overhead_height=3, ocr_frames={3}, ocr_fn=lambda im, _: int(im[0, 0]),
        views=[("main", lambda im: im), ("corner", lambda im: im[:, :2] + 10, 4, 1)],
        batch_size=4, setup_gpu=lambda: (predict, predict))
    pf.run()
    assert not pf.error and calls == [4, 4, 3, 1, 1]
    assert [pf.take_main(i) for i in range(5)] == list(range(5))
    assert [pf.take_person(i, "main") for i in range(5)] == list(range(5))
    assert [pf.take_person(i, "corner") for i in range(5)] == [MISS, 11, 12, 13, MISS]
    assert pf.take_ocr(3, "red") == 3


def test_cross_view_embeddings_keep_order_and_missing_crops():
    a, b, c = [SimpleNamespace(box=i) for i in range(3)]
    calls = []
    def embed(items):
        calls.append(items)
        return [[None, "b"], ["c"]]
    embed_views(SimpleNamespace(embed_many=embed), [(1, [(a, None), (b, None)]), (2, [(c, None)])])
    assert calls == [[(1, [0, 1]), (2, [2])]]
    assert (a.embedding, b.embedding, c.embedding) == (None, "b", "c")


def test_tracking_only_requires_opt_in_and_no_scoring_consumers():
    from web.app import InferenceJob
    job = InferenceJob.__new__(InferenceJob)
    cfg = dict(floor_fuel_track=False, announcer=False, fuel_final_labels=False)
    job.config = JobConfig(cfg)
    assert not job._tracking_only()
    job.config = JobConfig(dict(cfg, resonance_tracking_only=True))
    assert job._tracking_only()
    for key in (*cfg, "headless"):
        job.config = JobConfig({**cfg, "resonance_tracking_only": True, key: key != "headless"})
        assert not job._tracking_only()


def test_profile_records_core_separately_and_stops_on_failure(monkeypatch):
    import web.match_profile as module
    job = SimpleNamespace()
    clock = iter([10., 20., 25.])
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    timings = {"total": 6.}
    @profile_match
    async def process(job):
        job.match_profile.record(timings)
        job.match_profile.record(timings)
        raise RuntimeError("mock job abort")
    with pytest.raises(RuntimeError, match="abort"):
        asyncio.run(process(job))
    assert timings["total"] == 15. and timings["core"] == 6.
    assert job.match_profile.stop.is_set()


def test_terminal_failure_aborts_sweep_and_closes_workers(tmp_path):
    from web.field.mask_tracker import MaskFieldTracker
    from web.field.selective_prop import SelectiveConfig
    frame = tmp_path / "00000.jpg"
    assert cv2.imwrite(str(frame), np.zeros((10, 10, 3), np.uint8))
    closed = []

    def detect(*_):
        raise DetectionFailure("out of memory on one frame")

    detect.close = lambda: closed.append(True)
    tracker = MaskFieldTracker(predictor=object())
    with pytest.raises(DetectionFailure):
        tracker.track_selective(str(tmp_path), detect, SelectiveConfig())
    assert closed == [True]


def test_tracking_only_prefetch_still_detects_people(monkeypatch):
    from web import app
    job = app.InferenceJob.__new__(app.InferenceJob)
    job.config = JobConfig(dict(resonance_tracking_only=True, floor_fuel_track=False,
                                announcer=False, fuel_final_labels=False, analysis_batch=4))
    job.use_mask_tracker, job._stopped, job.team_reader = True, False, "jev"
    job.video_path, job.overhead_height, job.timings = "unused", 4, {}
    job.views = [SimpleNamespace(name="main", extract=lambda im: im)]
    calls = []

    def load(path):
        assert path.endswith("yolo26n.pt")
        def predict(ims, **kw):
            assert kw["classes"] == [0]
            calls.append(len(ims))
            return [SimpleNamespace(xyxy=[(0, 0, 1, 1)]) for _ in ims]
        return predict

    monkeypatch.setattr(app, "YOLO", load)
    monkeypatch.setattr(app.sv.Detections, "from_ultralytics", lambda x: x)
    monkeypatch.setattr(app.cv2, "VideoCapture", lambda _: SimpleNamespace(
        set=lambda *_: None, grab=lambda: True, release=lambda: None,
        read=lambda: (True, np.zeros((5, 5, 3), np.uint8))))

    async def run():
        pf = job._start_analysis_prefetch([0, 2, 4, 6, 8], "cuda")
        await job._analysis_prefetch_task
        assert pf.error is None
        assert pf.take_main(2) is MISS and pf.take_ocr(2, "red") is MISS
        assert pf.take_person(2, "main") == [(0, 0, 1, 1)]
        await job._finish_analysis_prefetch()

    asyncio.run(run())
    assert calls == [4, 1]
