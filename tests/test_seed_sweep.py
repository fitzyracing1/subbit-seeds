# Copyright (c) 2026 Joshua Almeida
"""Offline tests for the base-seed sweep helpers (no MNIST download)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import seed_sweep


def test_summarize_empty():
    assert seed_sweep.summarize([]) == {"best": None, "median": None, "worst": None}


def test_summarize_odd_and_even():
    assert seed_sweep.summarize([0.2, 0.4, 0.3]) == {
        "best": 0.4, "median": 0.3, "worst": 0.2,
    }
    assert seed_sweep.summarize([0.1, 0.2, 0.3, 0.4])["median"] == 0.25


def test_settings_are_the_published_operating_points():
    names = [s["name"] for s in seed_sweep.SETTINGS]
    assert names == ["0.53", "0.28", "0.09"]
    for s in seed_sweep.SETTINGS:
        assert s["name"] in seed_sweep.PUBLISHED
        assert s["search"] is True
        assert s["scale_bits"] == 4
        assert s["stages"] == 1


def test_leaderboard_reports_only_supplied_numbers(tmp_path):
    rows = [
        {"setting": "0.53", "base_seed": 0, "acc_finetuned": 0.9603,
         "acc_post": 0.5573, "bits_per_weight": 0.52842, "secs": 1.5},
        {"setting": "0.53", "base_seed": 1, "acc_finetuned": 0.9671,
         "acc_post": 0.6243, "bits_per_weight": 0.52842, "secs": 1.6},
        {"setting": "0.28", "base_seed": 0, "acc_finetuned": 0.9097,
         "acc_post": 0.1746, "bits_per_weight": 0.27884, "secs": 1.4},
        {"setting": "0.09", "base_seed": 0, "acc_finetuned": 0.8481,
         "acc_post": 0.0889, "bits_per_weight": 0.09165, "secs": 1.7},
    ]
    path = tmp_path / "LEADERBOARD.md"
    seed_sweep.write_leaderboard(
        rows,
        {"cpus": 8, "workers": 4, "ft_steps": 600, "wall_secs": 12.5,
         "seeds_requested": 2, "dataset": "mnist", "fp32_acc": 0.9786},
        path=path,
    )
    text = path.read_text()
    assert "96.71%" in text
    assert "90.97%" in text
    assert "84.81%" in text
    assert "base_seed` 1" in text or "base_seed 1" in text
    assert "12.5 seconds" in text
    assert "0.2 minutes" in text or "0.21 minutes" in text
    assert "python benchmarks/seed_sweep.py --reproduce 0.53" in text
    # Must not invent a seed that was not in the rows.
    assert "base_seed` 2" not in text
    assert "base_seed 2" not in text
