from pathlib import Path
from functools import lru_cache

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def get_config(path: str = "configs/config.yaml") -> dict:
    load_dotenv(ROOT / ".env")
    with open(ROOT / path, "r") as f:
        return yaml.safe_load(f)