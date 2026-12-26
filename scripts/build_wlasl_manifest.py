"""Build a CSV manifest of locally available WLASL videos for a given split file.

Trimming is detected per video, so pre-cut and full-length videos can be mixed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_paths

TOLERANCE = 2  # frames


def trim_range(n_frames: int, start: int, end: int) -> tuple[int, int, str]:
    """Return (frame_start, frame_end, status) for one video file."""
    if end <= 0:
        return 1, -1, "no_trim_needed"
    if abs(n_frames - (end - start + 1)) <= TOLERANCE:
        return 1, -1, "already_trimmed"
    if n_frames >= end - TOLERANCE:
        return start, end, "trimmed_by_pipeline"
    return 1, -1, "unclear"


def count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def main() -> None:
    paths = load_paths()
    wlasl_cfg = paths["wlasl"]
    proj_cfg = paths["project"]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="wlasl100", choices=list(wlasl_cfg["splits"].keys()))
    parser.add_argument("--video-dir", type=Path, default=wlasl_cfg["videos_dir"])
    args = parser.parse_args()

    wlasl_data = json.loads(Path(wlasl_cfg["metadata_json"]).read_text(encoding="utf-8"))
    split_data = json.loads(Path(wlasl_cfg["splits"][args.subset]).read_text(encoding="utf-8"))
    interim = Path(proj_cfg["interim_dir"])
    out = interim / f"{args.subset}_manifest.csv"

    meta = {
        inst["video_id"]: {**inst, "gloss": entry["gloss"]}
        for entry in wlasl_data
        for inst in entry["instances"]
    }

    rows, missing = [], []
    for vid, info in split_data.items():
        m = meta.get(vid)
        video_path = args.video_dir / f"{vid}.mp4"
        if m is None or not video_path.exists():
            missing.append({"video_id": vid, "split": info["subset"], "gloss": m["gloss"] if m else ""})
            continue
        n = count_frames(video_path)
        if n <= 0:  # unreadable or incomplete file
            missing.append({"video_id": vid, "split": info["subset"], "gloss": m["gloss"]})
            continue
        start, end, status = trim_range(n, int(m.get("frame_start", 1)), int(m.get("frame_end", -1)))
        xmin, ymin, xmax, ymax = m.get("bbox", [0, 0, 0, 0])
        rows.append({
            "video_id": vid, "video_path": str(video_path), "gloss": m["gloss"],
            "label_id": int(info["action"][0]), "split": info["subset"],
            "frame_start": start, "frame_end": end, "trim_status": status,
            "bbox_xmin": xmin, "bbox_ymin": ymin, "bbox_xmax": xmax, "bbox_ymax": ymax,
            "signer_id": m.get("signer_id", -1),
        })

    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    pd.DataFrame(missing, columns=["video_id", "split", "gloss"]).to_csv(
        interim / f"{args.subset}_missing.csv", index=False)

    print(f"Saved {len(df)} of {len(split_data)} videos to {out}")
    for split in ("train", "val", "test"):
        have = int((df["split"] == split).sum()) if rows else 0
        miss = sum(m["split"] == split for m in missing)
        print(f"  {split:5s} available={have:5d} missing={miss}")
    if rows:
        print("Trim status:")
        print(df["trim_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
