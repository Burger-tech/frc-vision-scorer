"""web/batch_detect.py: batched detection for selective tracking's sweep."""
import numpy as np

from web import batch_detect as bd


class _Boxes:
    def __init__(self, conf):
        import torch
        self.conf = torch.tensor(conf)

    def __len__(self):
        return len(self.conf)


class _Res:
    def __init__(self, conf):
        self.boxes = _Boxes(conf)

    def __getitem__(self, keep):
        return _Res([c for c, k in zip(self.boxes.conf.tolist(), keep.tolist()) if k])


def test_take_narrows_to_the_asked_confidence_and_only_for_that_frame():
    model, frame, other = object(), np.zeros((2, 2)), np.zeros((2, 2))
    with bd.use_precomputed(frame, {id(model): (_Res([0.9, 0.3, 0.15]), 0.12)}):
        assert bd.take(model, frame, 0.25).boxes.conf.tolist() == [0.8999999761581421, 0.30000001192092896]
        assert bd.take(model, frame, 0.10) is None      # below what was run: run it for real
        assert bd.take(model, other, 0.25) is None      # another image
        assert bd.take(object(), frame, 0.25) is None   # another model
    assert bd.take(model, frame, 0.25) is None          # outside the context


def test_the_batcher_runs_each_model_once_per_batch_in_order():
    calls = []

    def call(model, images):
        calls.append(len(images))
        return [f"r{int(im[0, 0])}" for im in images]

    paths = [str(i) for i in range(5)]
    imread = lambda p: np.full((1, 1), int(p))
    b = bd.FrameBatcher(paths, [("m", call)], [0.12], batch=2, imread=imread)
    seen = []
    for i in range(5):
        img, res = b.get(i)
        seen.append((int(img[0, 0]), res[id("m")]))
    assert seen == [(i, (f"r{i}", 0.12)) for i in range(5)]
    assert calls == [2, 2, 1] and b.batches == 3
    b.close()


def test_unreadable_frames_get_no_results():
    b = bd.FrameBatcher(["a", "b"], [("m", lambda m, ims: ["x"] * len(ims))], [0.1], batch=2,
                        imread=lambda p: None if p == "a" else np.zeros((1, 1)))
    assert b.get(0) == (None, {})
    assert b.get(1)[1] == {id("m"): ("x", 0.1)}
