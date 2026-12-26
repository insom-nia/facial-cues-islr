"""Train all four configurations with all seeds. Finished runs are skipped.

Results go to results/<id>/, where <id> changes whenever the data, settings or
code change, so old results are never mixed with new ones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import landmarks_dir, load_config, load_paths
from src.features import CONFIGS
from src.training import load_items, train_one


def fingerprint(manifest: pd.DataFrame, folder: Path, cfg: dict) -> str:
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for name in ("features.py", "model.py", "training.py"):
        h.update((ROOT / "src" / name).read_text(encoding="utf-8").encode())
    for row in manifest.sort_values("video_id").itertuples():
        h.update(f"{row.video_id},{row.split},{row.label_id},".encode())
        h.update((folder / f"{row.video_id}.npz").read_bytes())
    return h.hexdigest()[:10]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-missing", action="store_true",
                        help="train even if some videos have no landmarks (preliminary runs only)")
    args = parser.parse_args()

    paths, cfg = load_paths(), load_config()
    folder = landmarks_dir(paths, cfg["extraction"]["crop_to_bbox"])
    manifest = pd.read_csv(paths["project"]["manifest_csv"], dtype={"video_id": str})
    have = manifest["video_id"].map(lambda v: (folder / f"{v}.npz").exists())
    if (~have).any():
        if not args.allow_missing:
            raise SystemExit(f"{(~have).sum()} videos have no landmarks in {folder}. Run extraction first.")
        manifest = manifest[have]
    if set(manifest["split"]) != {"train", "val", "test"}:
        raise SystemExit("The manifest needs train, val and test videos.")

    num_classes = int(manifest["label_id"].max()) + 1
    run_dir = Path(paths["project"]["results_dir"]) / fingerprint(manifest, folder, cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(run_dir / "manifest.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (run_dir.parent / "latest.txt").write_text(run_dir.name, encoding="utf-8")
    print(f"Results folder: {run_dir}")

    for name in CONFIGS:
        splits = None
        for seed in cfg["training"]["seeds"]:
            target = run_dir / f"{name}_seed{seed}.npz"
            if target.exists():
                print(f"{name} seed {seed}: done, skipping")
                continue
            splits = splits or load_items(manifest, folder, name)
            r = train_one(splits, num_classes, cfg["training"], seed)
            tmp = target.with_suffix(".tmp")
            with open(tmp, "wb") as handle:
                np.savez(handle, logits=r["logits"], labels=r["labels"],
                         val_top1=r["val_top1"], best_epoch=r["best_epoch"])
            tmp.replace(target)
            t = r["test"]
            print(f"{name} seed {seed}: epoch {r['best_epoch']} val {r['val_top1']:.3f} "
                  f"test top1 {t['top1']:.3f} top5 {t['top5']:.3f}")


if __name__ == "__main__":
    main()
