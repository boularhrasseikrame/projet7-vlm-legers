import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def config(name=None):
    cfg = yaml.safe_load((ROOT / "configs/base.yaml").read_text("utf8"))
    if name:
        cfg |= yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text("utf8"))
    raw = ROOT / cfg["cache_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    return cfg, raw
