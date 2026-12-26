"""Data loading, training loop and metrics."""
from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.features import build_features, resample
from src.model import SignTransformer


class SignDataset(Dataset):
    def __init__(self, items: list, num_frames: int, augment: bool):
        self.items, self.num_frames, self.augment = items, num_frames, augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        x, y = self.items[i]
        if self.augment:
            x = resample(x, self.num_frames, random.uniform(0, 0.15), random.uniform(0.85, 1.0))
            # Scale jitter and noise. No horizontal flip: handedness matters.
            x = x * random.uniform(0.9, 1.1) + np.random.normal(0, 0.005, x.shape).astype(np.float32)
        else:
            x = resample(x, self.num_frames)
        return torch.from_numpy(x.copy()), y


def load_items(manifest: pd.DataFrame, folder, config: str) -> dict[str, list]:
    splits: dict[str, list] = {"train": [], "val": [], "test": []}
    for row in manifest.itertuples():
        with np.load(folder / f"{row.video_id}.npz") as d:
            x = build_features({k: d[k] for k in d.files}, config)
        splits[row.split].append((x, int(row.label_id)))
    return splits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    order = np.argsort(-logits, axis=1)
    top1 = order[:, 0] == labels
    top5 = (order[:, :5] == labels[:, None]).any(axis=1)
    per_class = [top1[labels == c].mean() for c in np.unique(labels)]
    return {"top1": float(top1.mean()), "top5": float(top5.mean()),
            "per_class_top1": float(np.mean(per_class))}


def train_one(splits: dict, num_classes: int, cfg: dict, seed: int) -> dict:
    """Train with early stopping on val, then evaluate the test split once."""
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = cfg["num_frames"]
    loaders = {
        name: DataLoader(SignDataset(items, n, augment=name == "train"),
                         batch_size=cfg["batch_size"], shuffle=name == "train")
        for name, items in splits.items()
    }
    model = SignTransformer(splits["train"][0][0].shape[1], num_classes, n, cfg["d_model"],
                            cfg["heads"], cfg["layers"], cfg["dropout"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, cfg["epochs"])
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for x, y in loaders["train"]:
            optimiser.zero_grad()
            loss_fn(model(x.to(device)), y.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        scheduler.step()
        val = metrics(*predict(model, loaders["val"], device))["top1"]
        if val > best:
            best, best_state, best_epoch = val, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= cfg["patience"]:
            break

    model.load_state_dict(best_state)
    logits, labels = predict(model, loaders["test"], device)
    return {"val_top1": best, "best_epoch": best_epoch, "test": metrics(logits, labels),
            "logits": logits, "labels": labels}
