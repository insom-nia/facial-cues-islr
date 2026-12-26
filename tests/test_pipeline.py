import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.features import CONFIGS, FACE_IDX, build_features


def fake(frames=20):
    d = {"width": 640, "height": 480}
    for part, n in {"pose": 33, "face": 478, "left_hand": 21, "right_hand": 21}.items():
        d[part] = np.random.rand(frames, n, 3).astype(np.float32)
        d[f"{part}_detected"] = np.ones(frames, bool)
    return d


def test_each_config_only_uses_its_parts():
    a = fake()
    b = {**a, "face": np.random.rand(20, 478, 3).astype(np.float32)}
    for name, parts in CONFIGS.items():
        same = np.array_equal(build_features(a, name), build_features(b, name))
        assert same == ("face" not in parts)


def test_missing_detections_give_no_nan():
    d = fake()
    for part in ("pose", "face", "left_hand", "right_hand"):
        d[part][:] = np.nan
        d[f"{part}_detected"][:] = False
    for name in CONFIGS:
        assert np.isfinite(build_features(d, name)).all()


def test_face_indices_unique():
    assert len(set(FACE_IDX)) == len(FACE_IDX)


def test_trim_detection():
    from build_wlasl_manifest import trim_range
    assert trim_range(50, 101, 150) == (1, -1, "already_trimmed")
    assert trim_range(500, 101, 150) == (101, 150, "trimmed_by_pipeline")
    assert trim_range(80, 1, -1) == (1, -1, "no_trim_needed")
    assert trim_range(90, 101, 150)[2] == "unclear"
