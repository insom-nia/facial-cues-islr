"""Report landmark shapes and detection rates for one or more landmark folders.

python scripts/check_landmarks.py data/interim/landmarks data/interim/landmarks_crop
Only videos present in every folder are compared.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

PARTS = ("pose", "face", "left_hand", "right_hand")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", type=Path, nargs="+")
    args = parser.parse_args()

    common = set.intersection(*[{p.name for p in d.glob("*.npz")} for d in args.dirs])
    if not common:
        raise SystemExit("No common .npz files found.")
    for folder in args.dirs:
        rates = {p: [] for p in PARTS}
        shapes = {p: set() for p in PARTS}
        for name in sorted(common):
            with np.load(folder / name) as d:
                for part in PARTS:
                    rates[part].append(d[f"{part}_detected"].mean())
                    shapes[part].add(d[part].shape[1])
        print(f"\n{folder} ({len(common)} videos)")
        for part in PARTS:
            print(f"  {part:11s} points={sorted(shapes[part])} mean detected={np.mean(rates[part]):.1%} "
                  f"videos with none={sum(r == 0 for r in rates[part])}")


if __name__ == "__main__":
    main()
