"""web/frame_export.py: the threaded SAM3 frame export writes the same files as inline."""
from pathlib import Path

import numpy as np

from web.frame_export import FrameExporter


def _frames(n=24):
    rng = np.random.default_rng(7)
    return [rng.integers(0, 255, (699, 1920, 3), dtype=np.uint8) for _ in range(n)]


def _export(tmp: Path, workers: int, frames):
    tmp.mkdir()
    errors = []
    ex = FrameExporter(workers, lambda label, e: errors.append((label, e)), max_pending_per_worker=1)
    for i, f in enumerate(frames):
        ex.submit(f, (960, 350), str(tmp / f"{i:05d}.jpg"), str(i))
    ex.close()
    ex.close()  # twice is fine
    return errors, {p.name: p.read_bytes() for p in sorted(tmp.iterdir())}


def test_threaded_export_writes_the_same_bytes_as_inline(tmp_path):
    frames = _frames()
    e1, inline = _export(tmp_path / "inline", 1, frames)
    e2, pooled = _export(tmp_path / "pooled", 4, frames)
    assert not e1 and not e2
    assert len(inline) == len(frames)
    assert inline == pooled


def test_a_failed_write_is_reported_not_raised(tmp_path):
    errors = []
    ex = FrameExporter(3, lambda label, e: errors.append(label))
    ex.submit(np.zeros((10, 10, 3), np.uint8), (0, 0), str(tmp_path / "x.jpg"), "bad")
    ex.close()
    assert errors == ["bad"]
