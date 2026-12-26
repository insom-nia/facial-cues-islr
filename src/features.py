"""Turn raw landmarks into model inputs for each ablation configuration."""
from __future__ import annotations

import numpy as np

CONFIGS = {
    "hands": ("hands",),
    "hands_pose": ("hands", "pose"),
    "hands_face": ("hands", "face"),
    "hands_pose_face": ("hands", "pose", "face"),
}

# Arms only. Pose points 0-10 lie on the face and would leak facial information
# into the configurations without face.
POSE_IDX = [11, 12, 13, 14, 15, 16]

# Subset of the 478-point face mesh: lips, eyebrows, eyes.
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]
BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
EYES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
        362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
FACE_IDX = LIPS + BROWS + EYES
NOSE_TIP, EYE_OUTER_A, EYE_OUTER_B = 1, 33, 263


def _xy_pixels(data: dict, part: str) -> np.ndarray:
    """x, y in pixels. z is dropped: its origin differs between components."""
    size = np.array([data["width"], data["height"]], dtype=np.float32)
    return data[part][..., :2] * size


def body_reference(data: dict) -> tuple[np.ndarray, float]:
    """One origin and scale per clip from the shoulders.

    Used for normalisation in EVERY configuration, also those without pose input.
    """
    pose = _xy_pixels(data, "pose")
    shoulders = pose[:, [11, 12]]
    valid = ~np.isnan(shoulders).any(axis=(1, 2))
    if not valid.any():
        return np.array([data["width"] / 2, data["height"] / 2], np.float32), float(data["width"]) / 3
    centre = np.median(shoulders[valid].mean(axis=1), axis=0)
    width = np.median(np.linalg.norm(shoulders[valid, 0] - shoulders[valid, 1], axis=-1))
    return centre, max(float(width), 1.0)


def _flat(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x.reshape(len(x), -1)).astype(np.float32)


def build_features(data: dict, config: str) -> np.ndarray:
    """Return (frames, features). Missing detections are zeros plus a 0 flag."""
    parts = CONFIGS[config]
    centre, scale = body_reference(data)
    out = []
    for side in ("left_hand", "right_hand"):
        hand = _xy_pixels(data, side)
        wrist = hand[:, :1]
        out.append(_flat((wrist - centre) / scale))           # where the hand is
        out.append(_flat((hand - wrist) / scale * 3.0))       # hand shape
        out.append(data[f"{side}_detected"][:, None].astype(np.float32))
    if "pose" in parts:
        out.append(_flat((_xy_pixels(data, "pose")[:, POSE_IDX] - centre) / scale))
        out.append(data["pose_detected"][:, None].astype(np.float32))
    if "face" in parts:
        face = _xy_pixels(data, "face")
        eye = np.linalg.norm(face[:, EYE_OUTER_A] - face[:, EYE_OUTER_B], axis=-1)
        eye = np.where(eye > 1.0, eye, np.nan)[:, None, None]
        # Face-local coordinates: expression and mouth shape, not head position.
        out.append(_flat((face[:, FACE_IDX] - face[:, [NOSE_TIP]]) / eye))
        out.append(data["face_detected"][:, None].astype(np.float32))
    return np.concatenate(out, axis=1)


def resample(x: np.ndarray, num_frames: int, start: float = 0.0, end: float = 1.0) -> np.ndarray:
    """Pick num_frames evenly spaced frames from the [start, end] part of a clip."""
    last = len(x) - 1
    idx = np.linspace(start * last, end * last, num_frames).round().astype(int)
    return x[idx]
