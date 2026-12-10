"""Extract MediaPipe Holistic Landmarker landmarks from videos into .npz files.

Usage:
    # smoke test on one video (first 60 frames)
    python scripts/extract_landmarks.py path/to/video.mp4 --max-frames 60

    # a whole folder of videos
    python scripts/extract_landmarks.py data/raw/videos --out data/interim/landmarks

Each output file holds, per component (pose, face, left_hand, right_hand):
    <name>           float32 array (frames, landmarks, 3) with x, y, z; NaN where not detected
    <name>_detected  bool array (frames,)
plus "fps" (float32).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_paths

PATHS = load_paths()
MODEL_PATH = PATHS["project"]["model_path"]


import argparse
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
MODEL_PATH = Path("models/holistic_landmarker.task")

# Expected landmark counts per component. The smoke test raises an error if
# the model returns a different number.
N_LANDMARKS = {"pose": 33, "face": 478, "left_hand": 21, "right_hand": 21}
RESULT_FIELDS = {
    "pose": "pose_landmarks",
    "face": "face_landmarks",
    "left_hand": "left_hand_landmarks",
    "right_hand": "right_hand_landmarks",
}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def _coord(value: float | None) -> float:
    return float(value) if value is not None else float("nan")


def result_to_frame(result) -> dict[str, np.ndarray | None]:
    """Convert one HolisticLandmarkerResult to {component: (N, 3) array or None}."""
    frame: dict[str, np.ndarray | None] = {}
    for name, field in RESULT_FIELDS.items():
        landmarks = getattr(result, field, None)
        if not landmarks:
            frame[name] = None
            continue
        if len(landmarks) != N_LANDMARKS[name]:
            raise ValueError(
                f"{name}: got {len(landmarks)} landmarks, expected {N_LANDMARKS[name]}. "
                "Update N_LANDMARKS if this is the new model output."
            )
        frame[name] = np.array(
            [[_coord(lm.x), _coord(lm.y), _coord(lm.z)] for lm in landmarks],
            dtype=np.float32,
        )
    return frame


def pack_frames(frames: list[dict[str, np.ndarray | None]], fps: float) -> dict[str, np.ndarray]:
    """Stack per-frame results into arrays, with NaN and a detected mask for gaps."""
    out: dict[str, np.ndarray] = {"fps": np.float32(fps)}
    for name, n in N_LANDMARKS.items():
        values = np.full((len(frames), n, 3), np.nan, dtype=np.float32)
        detected = np.zeros(len(frames), dtype=bool)
        for t, frame in enumerate(frames):
            if frame[name] is not None:
                values[t] = frame[name]
                detected[t] = True
        out[name] = values
        out[f"{name}_detected"] = detected
    return out


def extract_video(
    video_path: Path,
    model_path: Path,
    max_frames: int | None = None,
    frame_start: int = 1,
    frame_end: int = -1,
) -> dict[str, np.ndarray]:
    """Run the Holistic Landmarker over a frame range [frame_start, frame_end] (1-based)."""
    options = vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    start_idx = max(0, frame_start - 1)
    end_idx = frame_end - 1 if frame_end > 0 else None

    frames: list[dict[str, np.ndarray | None]] = []
    try:
        with vision.HolisticLandmarker.create_from_options(options) as landmarker:
            raw_index = 0
            clip_index = 0
            while True:
                if end_idx is not None and raw_index > end_idx:
                    break
                if max_frames is not None and clip_index >= max_frames:
                    break

                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if raw_index < start_idx:
                    raw_index += 1
                    continue

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                timestamp_ms = int(round(clip_index * 1000.0 / fps))
                frames.append(result_to_frame(landmarker.detect_for_video(image, timestamp_ms)))
                raw_index += 1
                clip_index += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frames read from {video_path} (range {frame_start}..{frame_end})")
    return pack_frames(frames, fps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, nargs="?", default=None, help="a video file or a folder of videos")
    parser.add_argument("--manifest", type=Path, default=PATHS["project"]["manifest_csv"], help="CSV manifest path")
    parser.add_argument("--out", type=Path, default=PATHS["project"]["landmarks_dir"])
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N frames per video")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N items (for smoke tests)")
    parser.add_argument("--overwrite", action="store_true", help="re-extract existing outputs")
    args = parser.parse_args()

    if args.manifest is None and args.source is None:
        raise SystemExit("Provide either a positional `source` path or `--manifest <csv>`.")

    model_path = ensure_model()
    args.out.mkdir(parents=True, exist_ok=True)

    # Build unified work list: (item_id, video_path, frame_start, frame_end)
    items: list[tuple[str, Path, int, int]] = []
    if args.manifest is not None:
        df = pd.read_csv(args.manifest)
        for row in df.itertuples():
            items.append((str(row.video_id), Path(row.video_path), int(row.frame_start), int(row.frame_end)))
    else:
        for v in find_videos(args.source):
            items.append((v.stem, v, 1, -1))

    if args.limit is not None:
        items = items[: args.limit]
    if not items:
        raise SystemExit("No videos found to process.")

    failed: list[str] = []
    for i, (item_id, video, f_start, f_end) in enumerate(items, start=1):
        target = args.out / f"{item_id}.npz"
        if target.exists() and not args.overwrite:
            print(f"[{i}/{len(items)}] skip {item_id} (already extracted)")
            continue
        try:
            data = extract_video(video, model_path, args.max_frames, f_start, f_end)
        except Exception as exc:
            print(f"[{i}/{len(items)}] FAILED {item_id}: {exc}")
            failed.append(f"{item_id}\t{exc}")
            continue
        np.savez_compressed(target, **data)
        n_frames = len(data["pose_detected"])
        rates = " ".join(f"{name}={data[f'{name}_detected'].mean():.0%}" for name in N_LANDMARKS)
        print(f"[{i}/{len(items)}] {item_id}: {n_frames} frames, detected: {rates}")

    if failed:
        (args.out / "failed.txt").write_text("\n".join(failed) + "\n", encoding="utf-8")
        print(f"{len(failed)} video(s) failed, see {args.out / 'failed.txt'}")


def find_videos(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)


if __name__ == "__main__":
    main()