import sys

import cv2
import numpy as np
import pandas as pd

vid = sys.argv[1]
manifest = pd.read_csv("data/interim/wlasl100_manifest.csv", dtype={"video_id": str})
row = manifest.set_index("video_id").loc[vid]
data = np.load(f"data/interim/landmarks/{vid}.npz")
size = np.array([int(data["width"]), int(data["height"])])

cap = cv2.VideoCapture(row["video_path"])
cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_start"]) - 1)
out = cv2.VideoWriter(f"data/interim/preview_{vid}.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                      float(data["fps"]), (int(size[0]), int(size[1])))

for i in range(len(data["pose"])):
    ok, frame = cap.read()
    if not ok:
        break
    for part, colour in (("left_hand", (0, 255, 0)), ("right_hand", (0, 0, 255))):
        if data[f"{part}_detected"][i]:
            for x, y in data[part][i, :, :2] * size:
                cv2.circle(frame, (int(x), int(y)), 2, colour, -1)
    out.write(frame)
out.release()