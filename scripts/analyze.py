"""Summarise the latest run: tables, confidence intervals and per-sign differences."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, load_paths
from src.features import CONFIGS
from src.training import metrics

COMPARISONS = [("hands_face", "hands"), ("hands_pose_face", "hands_pose"), ("hands_pose", "hands")]


def bootstrap_ci(diff: np.ndarray, n: int = 10000) -> tuple[float, float]:
    """95% interval for the mean per-video difference (resampling test videos)."""
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    paths, seeds = load_paths(), load_config()["training"]["seeds"]
    results = Path(paths["project"]["results_dir"])
    run_dir = results / (results / "latest.txt").read_text(encoding="utf-8").strip()
    manifest = pd.read_csv(run_dir / "manifest.csv")
    test = manifest[manifest["split"] == "test"]
    glosses = manifest.drop_duplicates("label_id").set_index("label_id")["gloss"]

    rows, correct, labels = [], {}, None
    for name in CONFIGS:
        scores, hits = [], []
        for seed in seeds:
            with np.load(run_dir / f"{name}_seed{seed}.npz") as d:
                labels = d["labels"]
                scores.append(metrics(d["logits"], labels))
                hits.append(d["logits"].argmax(axis=1) == labels)
        correct[name] = np.mean(hits, axis=0)  # per test video, averaged over seeds
        row = {"config": name}
        for key in ("top1", "top5", "per_class_top1"):
            values = 100 * np.array([s[key] for s in scores])
            row[key] = f"{values.mean():.1f} +/- {values.std():.1f}"
        rows.append(row)

    summary = pd.DataFrame(rows)
    print(f"Run {run_dir.name}, {len(test)} test videos, {len(seeds)} seeds\n")
    print(summary.to_string(index=False))
    summary.to_csv(run_dir / "summary.csv", index=False)

    tex = [r"\begin{tabular}{lccc}", r"\hline",
           r"Configuration & Top-1 (\%) & Top-5 (\%) & Per-class (\%) \\", r"\hline"]
    for r in rows:
        cells = [r["config"].replace("_", " + ")] + [r[k].replace("+/-", r"$\pm$")
                                                      for k in ("top1", "top5", "per_class_top1")]
        tex.append(" & ".join(cells) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    (run_dir / "summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    print("\nTop-1 differences in percentage points, 95% bootstrap interval:")
    for a, b in COMPARISONS:
        diff = correct[a] - correct[b]
        low, high = bootstrap_ci(diff)
        print(f"  {a} - {b}: {100 * diff.mean():+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]")

    per_sign = pd.DataFrame({"label_id": labels, **correct}).groupby("label_id").mean()
    per_sign.insert(0, "test_videos", pd.Series(labels).value_counts())
    per_sign.insert(0, "gloss", glosses)
    for a, b in COMPARISONS:
        per_sign[f"{a}_minus_{b}"] = per_sign[a] - per_sign[b]
    per_sign.to_csv(run_dir / "per_sign.csv", index=False)

    categories = Path(paths["project"]["categories_csv"])
    if not categories.exists():
        categories.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"gloss": sorted(glosses), "category": ""}).to_csv(categories, index=False)
        print(f"\nCreated {categories}. Fill in the category column and rerun for per-category results.")
        return
    merged = per_sign.merge(pd.read_csv(categories).dropna(), on="gloss")
    if not merged.empty:
        cols = list(CONFIGS)
        # Weighted by the number of test videos per sign.
        weighted = merged[cols].mul(merged["test_videos"], axis=0).groupby(merged["category"]).sum()
        table = weighted.div(merged.groupby("category")["test_videos"].sum(), axis=0)
        print("\nTop-1 per category:\n" + (100 * table).round(1).to_string())
        table.to_csv(run_dir / "per_category.csv")


if __name__ == "__main__":
    main()
