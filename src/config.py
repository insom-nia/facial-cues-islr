"""Load centralized project and WLASL paths from paths.yaml."""
from __future__ import annotations

from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_paths(config_path: Path | None = None) -> dict:
    cfg_file = config_path or (PROJECT_ROOT / "paths.yaml")
    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))

    def resolve(val):
        if isinstance(val, dict):
            return {k: resolve(v) for k, v in val.items()}
        if isinstance(val, str):
            p = Path(val)
            return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
        return val

    return resolve(raw)