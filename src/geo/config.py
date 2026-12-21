"""Paths, settings and YAML config loading."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"

MOCK = os.environ.get("GEO_MOCK") == "1"

# Mock mode (offline demo/tests) is sandboxed so it can never touch real data/outputs.
_default_base = ROOT / "data" / "mock" if MOCK else ROOT / "data"
DB_PATH = Path(os.environ.get("GEO_DB", _default_base / "geo.db"))
OUTPUT_DIR = Path(os.environ.get("GEO_OUTPUT_DIR", (ROOT / "data" / "mock" / "output") if MOCK else (ROOT / "output")))


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def settings() -> dict:
    cfg = load_yaml("settings.yaml")
    if MOCK:
        # Hashed bag-of-words vectors are much less similar than real embeddings.
        cfg["cluster_center_embeddings"] = False
        cfg["cluster_assign_threshold"] = 0.45
        cfg["cluster_new_distance"] = 0.55
        cfg["cluster_merge_threshold"] = 0.85
        cfg["gemini_min_interval_s"] = 0
        cfg["sov_repeats"] = 3
    if os.environ.get("SOV_GROUNDING", "").lower() in ("0", "false", "no"):
        cfg["sov_grounding"] = False
    for key in ("gemini_model", "embedding_model"):
        env = os.environ.get(key.upper())
        if env:
            cfg[key] = env
    return cfg


def brands() -> dict:
    return load_yaml("brands.yaml")


def subreddits() -> dict:
    return load_yaml("subreddits.yaml")


def buyer_questions() -> list[dict]:
    return load_yaml("buyer_questions.yaml")["questions"]
