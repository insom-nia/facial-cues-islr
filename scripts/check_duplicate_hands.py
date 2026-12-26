""" During early testing, some hands were not recognized correctly.
"""

from pathlib import Path

import numpy as np

for path in sorted(Path("data/interim/landmarks").glob("*.npz")):
    d = np.load(path)
    size = np.array([int(d["width"]), int(d["height"])])
    both = d["left_hand_detected"] & d["right_hand_detected"]
    if not both.any():
        continue
    left = d["left_hand"][both, :, :2] * size
    right = d["right_hand"][both, :, :2] * size
    gap = np.linalg.norm(left - right, axis=-1).mean(axis=1)
    hand_size = np.linalg.norm(np.ptp(right, axis=1), axis=-1)
    dup = int((gap < 0.25 * hand_size).sum())
    if dup:
        print(f"{path.stem}: {dup} of {len(both)} frames look duplicated")