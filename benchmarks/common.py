# Copyright (c) 2026 Joshua Almeida
"""Local helpers. The trained MLP checkpoint is cached in subbit's data dir."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

from subbit.data import data_dir  # noqa: E402


def cached_model(name, model, build):
    """Reuse the fp32 checkpoint from $SUBBIT_DATA (default ~/.cache/subbit)."""
    path = data_dir() / f"{name}.npz"
    if path.exists():
        return dict(np.load(path))
    p = build()
    np.savez(path, **p)
    return p


def write_csv(name, rows):
    path = RESULTS / f"{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def write_json(name, obj):
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2))
