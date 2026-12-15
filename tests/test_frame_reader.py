"""web/frame_reader.py: forward reads return exactly what seeking returns."""
import cv2
import numpy as np
import pytest

from web.frame_reader import ForwardReader


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("v") / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    rng = np.random.default_rng(0)
    for i in range(200):
        img = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        cv2.putText(img, str(i), (2, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        w.write(img)
    w.release()
    return path


def _seek(path, i):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def test_forward_back_and_far_reads_match_seeking(video):
    r = ForwardReader(video, max_forward=20)
    order = [10, 9, 10, 16, 15, 16, 60, 59, 60, 5, 199]   # motion-then-target pairs, a jump, a step back
    for i in order:
        assert np.array_equal(r.read(i), _seek(video, i)), i
    assert r.grabbed > 0 and r.seeks >= 3     # grabbed forward, sought for the jump and the step back
    assert r.read(500) is None                # past the end
    assert np.array_equal(r.read(3), _seek(video, 3))   # recovers after the end
    r.release()
    assert r.cap is None


def test_close_reads_grab_instead_of_seeking(video):
    r = ForwardReader(video)
    for i in (100, 105, 110, 140):
        r.read(i)
    assert r.seeks == 1 and r.grabbed == 4 + 4 + 29
