"""Build a CSV manifest of locally available WLASL videos for a given split file."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Allow importing src.config when invoked as `python scripts/build_wlasl_manifest.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_paths


def main() -> None:
    paths = load_paths()
    wlasl_cfg = paths["wlasl"]
    proj_cfg = paths["project"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="wlasl100", choices=list(wlasl_cfg["splits"].keys()))
    parser.add_argument("--wlasl-json", type=Path, default=wlasl_cfg["metadata_json"])
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=wlasl_cfg["videos_dir"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--already-trimmed",
        action="store_true",
        help="Set if videos come from pre-cut mirrors or WLASL preprocess.py output.",
    )
    args = parser.parse_args()

    if args.split_json is None:
        args.split_json = wlasl_cfg["splits"][args.subset]
    if args.out is None:
        args.out = Path(proj_cfg["interim_dir"]) / f"{args.subset}_manifest.csv"

    wlasl_data = json.loads(args.wlasl_json.read_text(encoding="utf-8"))
    split_data = json.loads(args.split_json.read_text(encoding="utf-8"))

    # Map video_id -> metadata from WLASL_v0.3.json
    meta_by_vid: dict[str, dict] = {}
    for entry in wlasl_data:
        gloss = entry["gloss"]
        for inst in entry["instances"]:
            vid = inst["video_id"]
            meta_by_vid[vid] = {
                "gloss": gloss,
                "frame_start": int(inst.get("frame_start", 1)),
                "frame_end": int(inst.get("frame_end", -1)),
                "bbox": inst.get("bbox", [0, 0, 0, 0]),
                "signer_id": inst.get("signer_id", -1),
            }

    rows = []
    missing = 0
    for vid, split_info in split_data.items():
        video_path = args.video_dir / f"{vid}.mp4"
        if not video_path.exists():
            missing += 1
            continue
        meta = meta_by_vid.get(vid)
        if meta is None:
            continue

        xmin, ymin, xmax, ymax = meta["bbox"]
        rows.append(
            {
                "video_id": vid,
                "video_path": str(video_path),
                "gloss": meta["gloss"],
                "label_id": int(split_info["action"][0]),
                "split": split_info["subset"],
                "frame_start": 1 if args.already_trimmed else meta["frame_start"],
                "frame_end": -1 if args.already_trimmed else meta["frame_end"],
                "bbox_xmin": xmin,
                "bbox_ymin": ymin,
                "bbox_xmax": xmax,
                "bbox_ymax": ymax,
                "signer_id": meta["signer_id"],
            }
        )

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} available clips to {args.out} ({missing} missing on disk).")
    if not df.empty:
        print(df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()