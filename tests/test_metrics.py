from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from causal_sdg import demographic_parity, fidelity_report, normalized_discounted_difference, two_sample_test


def test_demographic_parity():
    protected = np.array([1, 1, 0, 0, 0, 0])
    assert demographic_parity([6, 5, 4, 3, 2, 1], protected, k=2) == 0  # only protected candidates on top
    assert demographic_parity([1, 2, 3, 4, 5, 6], protected, k=4) == 2  # no protected candidate on top
    assert demographic_parity(np.zeros(6), protected, k=1) == 1  # a tie puts everyone in first position
    assert demographic_parity([6, 3, 5, 4, 2, 1], protected, k=3) == 1  # 1 of 2 against 2 of 4


def test_rnd_by_hand():
    # 10 candidates, 4 protected; 1 protected in the top 5, all 4 in the top 10
    scores = np.arange(10, 0, -1)
    protected = np.array([1, 0, 0, 0, 0, 1, 1, 1, 0, 0], dtype=bool)
    # the sum has only the term i=5 (at i=10 the difference is 0): |1/5 - 4/10| against a maximum of |4/5 - 4/10|
    assert normalized_discounted_difference(scores, protected, cutoffs=[5, 10]) == pytest.approx(0.5)
    assert normalized_discounted_difference(scores, protected, cutoffs=[10]) == 0


def test_rnd_stays_between_0_and_1():
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = rng.integers(5, 60)
        protected = np.arange(n) < rng.integers(1, n)
        scores = rng.integers(0, 10, n) + protected * rng.normal(0, 10)
        assert 0 <= normalized_discounted_difference(scores, protected) <= 1 + 1e-12


def test_rnd_normaliser_is_the_exact_maximum():
    for n, cutoffs in ((8, [2, 5]), (9, [2, 8]), (9, [3, 4, 7])):
        for n_protected in range(1, n):
            values = [normalized_discounted_difference(range(n, 0, -1), np.isin(range(n), rows), cutoffs)
                      for rows in combinations(range(n), n_protected)]
            assert max(values) == pytest.approx(1)


@pytest.mark.parametrize("scores, protected", [
    ([1, 2], [True]), ([1, 2], [True, True]), ([1, np.nan], [True, False]), ([1, 2], ["F", "M"]),
])
def test_metrics_reject_bad_input(scores, protected):
    with pytest.raises(ValueError):
        demographic_parity(scores, protected, k=1)


def test_fidelity_report():
    real = pd.DataFrame({"cat": list("aabb"), "num": [0, 0, 1, 1], "items": [["x"], ["x", "y"], ["y"], []]})
    fake = pd.DataFrame({"cat": list("abbb"), "num": [5, 6, 7, 8], "items": [["x"], ["y"], ["z"], ["z"]]})
    report = fidelity_report(real, fake)
    assert report["type"].to_dict() == {"cat": "categorical", "num": "numeric", "items": "list"}
    assert report["distance"].to_dict() == pytest.approx({"cat": 0.25, "num": 1.0, "items": 0.5})
    assert report.loc["items", "largest_gap"] == "z" and report.loc["items", "gap"] == 0.5
    assert report.index[0] == "num"
    assert (fidelity_report(real, real)["distance"] == 0).all()
    levels = pd.DataFrame({"skills": [{"sql": 0.5, "java": 1.0}, {"sql": 1.0}]})
    assert fidelity_report(levels, levels).loc["skills", "distance"] == 0


def test_two_sample_test():
    rng = np.random.default_rng(0)
    real, same = (pd.DataFrame({"a": rng.choice(list("xyz"), 400), "b": rng.integers(0, 3, 400)}) for _ in range(2))
    different = pd.DataFrame({"a": ["x"] * 400, "b": [0] * 400})
    assert two_sample_test(real, same, ["a", "b"], seed=0)["AUC test"] == pytest.approx(0.5, abs=0.15)
    assert two_sample_test(real, different, ["a", "b"], seed=0)["AUC test"] > 0.8
