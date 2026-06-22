from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "quant_insight.db"
DEFAULT_REGISTRY_PATH = ROOT_DIR / "registry" / "fund_registry.json"
