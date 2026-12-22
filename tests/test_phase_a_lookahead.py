"""phase_a_batch: the selective sweep's look-ahead gives the same detections
and hands out block embeddings (fakes for every model)."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import web.app as app_mod


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed_batch(self, frame, boxes):
        self.calls.append(("one", len(boxes)))
        return [np.full(4, float(frame[0, 0, 0]) + b[0]) for b in boxes]

    def embed_many(self, frames_boxes):
        self.calls.append(("many", len(frames_boxes)))
        return [[np.full(4, float(f[0, 0, 0]) + b[0]) for b in boxes] for f, boxes in frames_boxes]


def _job(monkeypatch, batch):
    job = app_mod.InferenceJob.__new__(app_mod.InferenceJob)
    job.config = SimpleNamespace(phase_a_batch=batch, selective_app_weight=0.3, sam3_parallel_views=False,
                                 motion_gated_conf=True, det_conf_floor=0.12, det_frac_backstop=0.5,
                                 ground_center_offset_m=0.0, alliance_by_territory=False)
    job.field_dims = None
    job.field_model = None
    job.detection_archive = SimpleNamespace(record=lambda *a, **k: None)
    job.robot_embedder = FakeEmbedder()
    job.person_model = lambda ims, **k: [None] * len(ims)
    job._select_unified_detector = lambda name: (None, None, None)
    seen = []

    def cascade(img, **kw):
        seen.append(("motion" in str(sorted(kw)), int(img[0, 0, 0])))
        v = int(img[0, 0, 0])
        return [((float(v), 1.0, float(v) + 5, 6.0), "red", True)]
    job._robot_seed_candidates = cascade
    monkeypatch.setattr(app_mod, "filter_field_robot_boxes", lambda boxes, *a, **k: list(range(len(boxes))))
    monkeypatch.setattr(app_mod, "push_from_camera", lambda *a, **k: None)
    return job, seen


@pytest.fixture
def frames(tmp_path):
    paths = []
    for i in range(10):
        p = tmp_path / f"{i:05d}.jpg"
        cv2.imwrite(str(p), np.full((8, 8, 3), 10 * i, np.uint8))
        paths.append(str(p))
    return paths


def _sweep(job, paths):
    view = SimpleNamespace(name="main", calibration=SimpleNamespace(image_to_field=lambda uv: (0.0, 0.0)))
    plan = SimpleNamespace(source_frames=list(range(len(paths))))
    det = job.make_frame_detect_fn(view, plan, 0.5, 0)
    emb = job.make_embed_frame_fn()
    out = []
    for i, p in enumerate(paths):
        d = det(i, p)
        e = emb(i, p, [x[0] for x in d]) if d else []
        out.append((d, [v.tolist() for v in e]))
    return out


def test_lookahead_matches_one_at_a_time(monkeypatch, frames):
    monkeypatch.setattr(app_mod, "_is_main_cam", lambda v: True, raising=False)
    job0, seen0 = _job(monkeypatch, 0)
    one = _sweep(job0, frames)
    job4, seen4 = _job(monkeypatch, 4)
    batched = _sweep(job4, frames)
    assert batched == one
    assert all(d for d, _e in one) and all(e for _d, e in one)   # real detections and embeddings
    assert seen4 == seen0                       # same cascade calls, same order, same motion pairs
    assert job4.robot_embedder.calls == [("many", 4), ("many", 4), ("many", 2)]
    assert all(c[0] == "one" for c in job0.robot_embedder.calls)


@pytest.mark.parametrize("error", ["first", "oom"])
def test_failed_batch_does_not_drop_or_duplicate_frames(monkeypatch, frames, error):
    monkeypatch.setattr(app_mod, "_is_main_cam", lambda v: True)
    ref, ref_seen = _job(monkeypatch, 0)
    job, seen = _job(monkeypatch, 8)
    calls = []

    def person(ims, **kwargs):
        calls.append(len(ims))
        if error == "first" and len(calls) == 1:
            raise RuntimeError("transient")
        if error == "oom" and len(ims) > 2:
            raise RuntimeError("CUDA out of memory")
        return [None] * len(ims)

    job.person_model = person
    assert _sweep(job, frames) == _sweep(ref, frames)
    assert seen == ref_seen
    assert calls == ([8] + [1] * 10 if error == "first" else [8, 4] + [2] * 5)
