"""The scorecard's paired merge rule (scripts/analysis/rally_scorecard.py, the user's rule from 12-13)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("rally_scorecard", Path(__file__).parents[1] / "scripts/analysis/rally_scorecard.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def cells(per_seed_by_cell):
    return {k: {"per_seed": v} for k, v in per_seed_by_cell.items()}


def test_paired_change_is_the_mean_of_per_seed_changes_over_shared_seeds():
    base = cells({("dm", "1.5"): {"1": 0.5, "2": 0.4, "3": 0.6}, ("gentle", "1.5"): {"1": 0.6, "2": 0.6, "3": 0.6}})
    cur = cells({("dm", "1.5"): {"1": 0.6, "2": 0.4, "3": 0.6, "9": 0.0}, ("gentle", "1.5"): {"1": 0.6, "2": 0.7, "3": 0.5}})
    per_cell, m, se, n = sc.paired(cur, base)
    assert n == 3  # seed 9 is not in the base
    # per seed: (0.1 + 0) / 2, (0 + 0.1) / 2, (0 - 0.1) / 2
    assert m == pytest.approx((0.05 + 0.05 - 0.05) / 3)
    assert se > 0
    assert per_cell[("dm", "1.5")][0] == pytest.approx(0.1 / 3)


def test_no_shared_seeds_gives_no_verdict():
    _, m, se, n = sc.paired(cells({("dm", "1.5"): {"1": 0.5}}), cells({("dm", "1.5"): {"2": 0.5}}))
    assert m is None and n == 0
