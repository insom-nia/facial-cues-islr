"""Extract MediaPipe landmarks from videos into .npz files.

Pose and face come from the Holistic Landmarker. Hands come from the separate Hand
Landmarker, which finds hands on its own instead of relying on the pose estimate.

Usage:
    # smoke test on one video (first 60 frames)
    python scripts/extract_landmarks.py path/to/video.mp4 --max-frames 60

    # a whole folder of videos
    python scripts/extract_landmarks.py data/raw/videos --out data/interim/landmarks

Each output file holds, per component (pose, face, left_hand, right_hand):
    <name>           float32 array (frames, landmarks, 3) with x, y, z; NaN where not detected
    <name>_detected  bool array (frames,)
plus "fps", "width", "height" (needed to undo the aspect ratio distortion),
and "frame_start", "frame_end" (used to detect outdated files).
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import landmarks_dir, load_config, load_paths

PATHS = load_paths()

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
MODEL_PATH = Path(PATHS["project"]["model_path"])
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
HAND_MODEL_PATH = MODEL_PATH.with_name("hand_landmarker.task")
# Pose indices of the signer's own left and right wrist.
POSE_WRISTS = {"left_hand": 15, "right_hand": 16}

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


def ensure_model(path: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading model to {path} ...")
        urllib.request.urlretrieve(url, path)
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


def assign_hands(
    pose: np.ndarray | None,
    hands: list[tuple[float, np.ndarray]],
    width: int,
    height: int,
) -> dict[str, np.ndarray | None]:
    """Label detections left or right by the nearest pose wrist, one hand per side.

    hands holds (score, (21, 3) normalised landmarks). Duplicates of the same hand
    are removed, as are detections far from both wrists.
    """
    out: dict[str, np.ndarray | None] = {side: None for side in POSE_WRISTS}
    if pose is None or not hands:
        return out
    size = np.array([width, height], dtype=np.float32)

    unique: list[np.ndarray] = []
    for _, points in sorted(hands, key=lambda h: -h[0]):
        xy = points[:, :2] * size
        extent = np.linalg.norm(np.ptp(xy, axis=0))
        if all(np.linalg.norm(xy - u[:, :2] * size, axis=1).mean() >= 0.25 * extent for u in unique):
            unique.append(points)

    shoulder_width = np.linalg.norm((pose[11, :2] - pose[12, :2]) * size)
    pairs = []
    for i, points in enumerate(unique):
        for side, index in POSE_WRISTS.items():
            distance = np.linalg.norm((points[0, :2] - pose[index, :2]) * size)
            if distance <= shoulder_width:
                pairs.append((distance, i, side))

    # Best total match first: most hands assigned, then smallest summed distance.
    options = [[p] for p in pairs] + [
        [a, b] for a in pairs for b in pairs if a[1] < b[1] and a[2] != b[2]
    ]
    if options:
        best = min(options, key=lambda o: (-len(o), sum(p[0] for p in o)))
        for _, i, side in best:
            out[side] = unique[i]
    return out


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
    bbox: tuple[int, int, int, int] | None = None,
    margin: float = 0.0,
    hand_model_path: Path = HAND_MODEL_PATH,
) -> dict[str, np.ndarray]:
    """Run both landmarkers over a frame range [frame_start, frame_end] (1-based)."""
    options = vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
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
        with vision.HolisticLandmarker.create_from_options(options) as landmarker, \
                vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker:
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

                if bbox is not None:
                    frame_bgr = crop(frame_bgr, bbox, margin)
                height, width = frame_bgr.shape[:2]
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
                timestamp_ms = int(round(clip_index * 1000.0 / fps))
                frame = result_to_frame(landmarker.detect_for_video(image, timestamp_ms))
                found = hand_landmarker.detect_for_video(image, timestamp_ms)
                hands = [
                    (handedness[0].score,
                     np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32))
                    for handedness, landmarks in zip(found.handedness, found.hand_landmarks)
                ]
                frame.update(assign_hands(frame["pose"], hands, width, height))
                frames.append(frame)
                raw_index += 1
                clip_index += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frames read from {video_path} (range {frame_start}..{frame_end})")
    data = pack_frames(frames, fps)
    data.update(width=np.int32(width), height=np.int32(height),
                frame_start=np.int32(frame_start), frame_end=np.int32(frame_end),
                hands_from=np.str_("hand_landmarker"))
    return data


def crop(frame: np.ndarray, bbox: tuple[int, int, int, int], margin: float) -> np.ndarray:
    """Crop to [xmin, ymin, xmax, ymax] plus margin. Invalid boxes keep the full frame."""
    h, w = frame.shape[:2]
    xmin, ymin, xmax, ymax = bbox
    dx, dy = (xmax - xmin) * margin, (ymax - ymin) * margin
    x0, x1 = max(0, int(xmin - dx)), min(w, int(xmax + dx))
    y0, y1 = max(0, int(ymin - dy)), min(h, int(ymax + dy))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return frame
    return frame[y0:y1, x0:x1]


def is_current(target: Path, frame_start: int, frame_end: int) -> bool:
    if not target.exists():
        return False
    with np.load(target) as d:
        return ("hands_from" in d and int(d["frame_start"]) == frame_start
                and int(d["frame_end"]) == frame_end)


def main() -> None:
    cfg = load_config()["extraction"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, nargs="?", default=None, help="a video file or a folder of videos")
    parser.add_argument("--manifest", type=Path, default=None, help="CSV manifest (default if no source)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--crop", action=argparse.BooleanOptionalAction, default=cfg["crop_to_bbox"])
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N frames per video")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N items")
    parser.add_argument("--overwrite", action="store_true", help="re-extract existing outputs")
    args = parser.parse_args()

    if args.source is None and args.manifest is None:
        args.manifest = Path(PATHS["project"]["manifest_csv"])
    out_dir = args.out or landmarks_dir(PATHS, args.crop)
    model_path = ensure_model()
    ensure_model(HAND_MODEL_PATH, HAND_MODEL_URL)
    out_dir.mkdir(parents=True, exist_ok=True)

    # (item_id, video_path, frame_start, frame_end, bbox)
    items = []
    if args.source is None:
        for row in pd.read_csv(args.manifest, dtype={"video_id": str}).itertuples():
            bbox = (row.bbox_xmin, row.bbox_ymin, row.bbox_xmax, row.bbox_ymax) if args.crop else None
            items.append((row.video_id, Path(row.video_path), int(row.frame_start), int(row.frame_end), bbox))
    else:
        items = [(v.stem, v, 1, -1, None) for v in find_videos(args.source)]

    if args.limit is not None:
        items = items[: args.limit]
    if not items:
        raise SystemExit("No videos found to process.")

    failed: list[str] = []
    for i, (item_id, video, f_start, f_end, bbox) in enumerate(items, start=1):
        suffix = f"_first{args.max_frames}" if args.max_frames is not None else ""
        target = out_dir / f"{item_id}{suffix}.npz"
        if not args.overwrite and is_current(target, f_start, f_end):
            print(f"[{i}/{len(items)}] skip {item_id} (already extracted)")
            continue
        try:
            data = extract_video(video, model_path, args.max_frames, f_start, f_end,
                                 bbox, cfg["crop_margin"])
        except Exception as exc:
            print(f"[{i}/{len(items)}] FAILED {item_id}: {exc}")
            failed.append(f"{item_id}\t{exc}")
            continue
        # Write to a temporary file first so an interrupted run leaves no broken output.
        tmp = target.with_suffix(".tmp")
        with open(tmp, "wb") as handle:
            np.savez_compressed(handle, **data)
        tmp.replace(target)
        n_frames = len(data["pose_detected"])
        rates = " ".join(f"{name}={data[f'{name}_detected'].mean():.0%}" for name in N_LANDMARKS)
        print(f"[{i}/{len(items)}] {item_id}: {n_frames} frames, detected: {rates}")

    failed_file = out_dir / "failed.txt"
    if failed:
        failed_file.write_text("\n".join(failed) + "\n", encoding="utf-8")
        raise SystemExit(f"{len(failed)} video(s) failed, see {failed_file}")
    failed_file.unlink(missing_ok=True)


def find_videos(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)


if __name__ == "__main__":
    main()