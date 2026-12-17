"""Общие пути и параметры фиксированной выборки."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source"
WORK = ROOT / "data" / "work"
CACHE = ROOT / "data" / "cache"

SEED = 42
N_USERS = 5_000
SPLIT = {"history": 0.70, "train": 0.20, "validation": 0.10}
