import numpy as np
import pandas as pd
import pytest

from causal_sdg import CPTData, PTData, exponential_tilting, make_dist_from_dataframe, move_dist_mass


@pytest.mark.parametrize("cpt, categories", [
    ({}, ["a"]),
    ({"x": [1.0]}, ["a"]),
    ({("x",): [0.5, 0.4]}, ["a", "b"]),
    ({("x",): [1.5, -0.5]}, ["a", "b"]),
    ({("x",): [1.0]}, ["a", "b"]),
    ({("x",): [1, 0], ("x", "y"): [1, 0]}, ["a", "b"]),
    ({("x",): [0.5, 0.5]}, ["a", "a"]),
])
def test_invalid_tables_are_rejected(cpt, categories):
    with pytest.raises(ValueError):
        CPTData(cpt, categories)


def test_ptdata_needs_the_empty_key_and_some_mass():
    for cpt in ({("x",): [1.0]}, {(): [0.0]}):
        with pytest.raises(ValueError):
            PTData(cpt, ["a"])


def test_missing_configurations():
    table = CPTData({("a", "x"): [1, 0], ("a", "y"): [0, 1], ("b", "x"): [0, 0]}, ["u", "v"])
    assert table.get_distribution(("c", "x")).tolist() == [0, 0]
    assert table.get_distribution(("b", "x"), fill_missing="uniform").tolist() == [0.5, 0.5]
    with pytest.warns(UserWarning):
        table.get_distribution(("c", "x"), verbose=True)

    with_marginal = CPTData(table.cpt, table.y_categories, marginal_on=0)
    assert with_marginal.get_distribution(("a", "z")).tolist() == [0.5, 0.5]
    assert with_marginal.copy().get_distribution(("a", "z")).tolist() == [0.5, 0.5]


def test_table_estimated_from_lists_keeps_types_and_weights_the_fallback_by_frequency():
    data = pd.DataFrame({"a": [1, 1, 1, 1, 2], "b": ["x", "x", "x", "y", "x"],
                         "y": [[10], [10], [10], [20], [10, 20]]})
    table = make_dist_from_dataframe(data, X=["a", "b"], Y="y", marginal_on="a")
    assert table.y_categories == [10, 20]
    assert table.get_probability((2, "x"), 20) == 0.5
    assert table.get_distribution((1, "never seen")).tolist() == [0.75, 0.25]
    assert table.to_dataframe().shape == (3, 2)
    assert "never seen" not in str(table)


def test_fallback_has_the_same_categories_as_the_table():
    data = pd.DataFrame({"a": ["u"] * 4, "b": ["x", "x", None, None], "y": ["p", "r", "q", "q"]})
    table = make_dist_from_dataframe(data, X=["a", "b"], Y="y", marginal_on="a")
    assert table.get_distribution(("u", "new")).tolist() == [0.5, 0.5]
    assert table.marginalized_cpt.y_categories == table.y_categories == ["p", "r"]


def test_sample_without_replacement_matches_numpy():
    np.random.seed(0)
    p = [0.5, 0.3, 0.15, 0.05]
    table = PTData({(): p}, list("abcd"))
    ours = pd.Series([tuple(table.sample(elements=2)) for _ in range(20_000)]).value_counts(normalize=True)
    numpy = pd.Series([tuple(np.random.choice(list("abcd"), 2, replace=False, p=p).tolist())
                       for _ in range(20_000)]).value_counts(normalize=True)
    assert ours.sub(numpy, fill_value=0).abs().max() < 0.015
    assert len(table.sample(elements=10)) == 4


def test_tilting():
    assert exponential_tilting([0.2, 0.3, 0.5], 0) == pytest.approx([0.2, 0.3, 0.5])
    assert exponential_tilting([0.5, 0.5], 1) == pytest.approx([1 / (1 + np.exp(-1)), np.exp(-1) / (1 + np.exp(-1))])
    assert exponential_tilting([0, 0.5, 0.5], 1e4).tolist() == [0, 1, 0]  # used to underflow to all zeros
    assert exponential_tilting([0.5, 0.5, 0], -1e4).tolist() == [0, 1, 0]
    assert exponential_tilting([0, 0], 1).tolist() == [0, 0]
    assert move_dist_mass({"a": 0.5, "b": 0.5}, 1)["a"] == pytest.approx(1 / (1 + np.exp(-1)))
    assert move_dist_mass({}, 1) == {}
