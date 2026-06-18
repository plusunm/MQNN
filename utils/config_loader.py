from pathlib import Path

import yaml


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else Path(__file__).resolve().parent.parent / "config" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)
