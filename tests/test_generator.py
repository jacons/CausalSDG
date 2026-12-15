import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from dowhy import gcm

from causal_sdg import (
    CausalGenerator, ConditionalMechanismFromDict, CPTData, FunctionApplying, List2NominalMechanism, PTData,
    ReplacementProcessing, StochasticMechanismFromDict, Str2ListProcessing,
)
from causal_sdg import causal_mechanisms

P_SKILLS = {"F": [0.5, 0.3, 0.2, 0.0], "M": [0.1, 0.2, 0.3, 0.4]}
HOURS = {("F", True): [0.9, 0.1], ("F", False): [0.5, 0.5], ("M", True): [0.5, 0.5], ("M", False): [0.1, 0.9]}


def make_generator(skills_num=lambda: np.random.randint(0, 4), **kwargs):
    """gender, parent -> hours (integers); gender -> skills (lists)"""
    graph = nx.DiGraph([("gender", "hours"), ("parent", "hours"), ("gender", "skills")])
    generator = CausalGenerator(graph, **kwargs)
    generator.custom_fit(None, {
        "gender": StochasticMechanismFromDict(PTData({(): [0.4, 0.6]}, ["F", "M"])),
        "parent": StochasticMechanismFromDict(PTData({(): [0.5, 0.5]}, [True, False])),
        "hours": ConditionalMechanismFromDict(CPTData(HOURS, [20, 40]), num_func=1),
        "skills": ConditionalMechanismFromDict(CPTData({(k,): v for k, v in P_SKILLS.items()}, list("abcd")),
                                               num_func=skills_num),
    })
    return generator


def test_types_survive():
    data = make_generator().sample(elements=200, seed=0)
    assert data["hours"].dtype == "int64" and data["parent"].dtype == bool
    assert all(isinstance(skills, list) for skills in data["skills"])
    assert {len(skills) for skills in data["skills"]} == {0, 1, 2, 3}


@pytest.mark.parametrize("n", [1, 2])
def test_small_samples_and_list_interventions(n):
    generator = make_generator(skills_num=2)
    assert len(generator.sample(elements=n)) == n
    data = generator.sample(elements=n, interventions={"skills": lambda s: s + ["z"]})
    assert all(skills[-1] == "z" for skills in data["skills"])


def test_frequencies_match_the_tables_across_chunks(monkeypatch):
    monkeypatch.setattr(causal_mechanisms, "_MAX_CELLS", 4_000)
    data = make_generator(skills_num=1).sample(elements=40_000, seed=1)
    assert (data["gender"] == "F").mean() == pytest.approx(0.4, abs=0.01)
    for (gender, parent), (p20, _) in HOURS.items():
        rows = data[(data["gender"] == gender) & (data["parent"] == parent)]
        assert (rows["hours"] == 20).mean() == pytest.approx(p20, abs=0.02)
    assert (data.loc[data["gender"] == "M", "skills"] == "d").mean() == pytest.approx(0.4, abs=0.02)


def test_seed_is_reproducible_and_does_not_touch_the_global_state():
    generator = make_generator()
    np.random.seed(5)
    expected = np.random.random()
    np.random.seed(5)
    first = generator.sample(elements=50, seed=3)
    assert np.random.random() == expected
    pd.testing.assert_frame_equal(first, generator.sample(elements=50, seed=3))
    assert not first.equals(generator.sample(elements=50, seed=4))


def test_interventions():
    generator = make_generator()
    data = generator.sample(elements=5_000, interventions={"gender": lambda _: "F"}, seed=0)
    assert set(data["gender"]) == {"F"}
    assert "d" not in set(data["skills"].explode())

    observed = generator.sample(elements=500, seed=1)
    observed.index = range(1000, 1500)
    new = generator.sample(observed_data=observed, interventions={"gender": lambda _: "F"}, seed=2)
    assert new.index.equals(observed.index)
    assert new["parent"].equals(observed["parent"])  # not a descendant of gender

    with pytest.raises(ValueError, match="not in the graph"):
        generator.sample(elements=5, interventions={"typo": lambda _: 1})


def test_sample_arguments():
    generator = make_generator()
    for kwargs in ({}, {"elements": 0}, {"observed_data": pd.DataFrame(), "interventions": {"gender": lambda x: x}}):
        with pytest.raises(ValueError):
            generator.sample(**kwargs)


def test_fill_missing_override_is_temporary():
    graph = nx.DiGraph([("a", "b")])
    generator = CausalGenerator(graph)
    generator.custom_fit(None, {
        "a": StochasticMechanismFromDict(PTData({(): [1.0]}, ["new"])),
        "b": ConditionalMechanismFromDict(CPTData({("old",): [0.5, 0.5]}, [1, 2]), num_func=1),
    })
    assert generator.sample(elements=5)["b"].isna().all()
    assert generator.sample(elements=5, fill_missing="uniform")["b"].isin([1, 2]).all()
    assert generator.sample(elements=5)["b"].isna().all()


# ---------------------------------------------------------------- counterfactuals

def test_counterfactual_without_a_real_change_returns_the_same_rows():
    generator = make_generator()
    observed = generator.sample(elements=2_000, seed=0)
    same = generator.counterfactual(observed, {"gender": lambda g: g, "parent": lambda p: p}, seed=1)
    pd.testing.assert_frame_equal(same, observed)


def test_counterfactuals_of_the_population_follow_the_interventional_distribution():
    """Averaging the posterior noise over the population gives the prior back, so do(F) must appear."""
    generator = make_generator(skills_num=2)
    observed = generator.sample(elements=40_000, seed=0)
    new = generator.counterfactual(observed, {"gender": lambda _: "F"}, seed=1)
    do = generator.sample(elements=40_000, interventions={"gender": lambda _: "F"}, seed=2)
    assert (new["hours"] == 20).mean() == pytest.approx((do["hours"] == 20).mean(), abs=0.01)
    gap = (new["skills"].map(tuple).value_counts(normalize=True)
           .sub(do["skills"].map(tuple).value_counts(normalize=True), fill_value=0).abs().max())
    assert gap < 0.015


def test_counterfactual_stability():
    """Gumbel-max property: Y moves from y to z only if the odds of z against y grow."""
    generator = make_generator()
    observed = generator.sample(elements=5_000, seed=0)
    observed = observed[observed["gender"] == "M"]
    new = generator.counterfactual(observed, {"gender": lambda _: "F"}, seed=1)
    # for women 20 hours is more likely, so nobody who already works 20 hours moves to 40
    assert (new.loc[observed["hours"] == 20, "hours"] == 20).all()
    assert (new.loc[observed["hours"] == 40, "hours"] == 20).any()


def test_counterfactual_rejects_impossible_rows_and_unknown_values():
    generator = make_generator()
    row = {"gender": ["F"], "parent": [True], "hours": [20]}
    with pytest.raises(ValueError, match="probability zero"):
        generator.counterfactual(pd.DataFrame({**row, "skills": [["d"]]}), {"gender": lambda _: "M"})
    with pytest.raises(ValueError, match="duplicates"):
        generator.counterfactual(pd.DataFrame({**row, "skills": [["a", "a"]]}), {"gender": lambda _: "M"})
    with pytest.raises(ValueError, match="Unknown"):
        generator.counterfactual(pd.DataFrame({**row, "skills": [["zzz"]]}), {"gender": lambda _: "M"})


def two_nodes(table, num_func, categories=("F", "M")):
    generator = CausalGenerator(nx.DiGraph([("a", "b")]))
    generator.custom_fit(None, {
        "a": StochasticMechanismFromDict(PTData({(): [0.5, 0.5]}, list(categories))),
        "b": ConditionalMechanismFromDict(table, num_func=num_func)})
    return generator


def test_counterfactual_restores_the_size_that_the_old_parents_had_cut():
    generator = two_nodes(CPTData({("F",): [0.5, 0.5, 0, 0], ("M",): [0.25] * 4}, list("wxyz")), num_func=3)
    observed = generator.sample(elements=500, seed=0)
    assert set(observed["b"].map(len)) == {2, 3}
    assert set(generator.counterfactual(observed, {"a": lambda _: "M"})["b"].map(len)) == {3}


def test_counterfactual_on_a_node_that_was_already_intervened():
    generator = two_nodes(CPTData({("F",): [1, 0], ("M",): [0.5, 0.5]}, ["u", "v"]), num_func=1)
    observed = generator.sample(elements=20, interventions={"b": lambda _: "v"}, seed=0)
    assert set(generator.counterfactual(observed, {"b": lambda _: "u"})["b"]) == {"u"}


def test_none_is_a_valid_value_and_keeps_integers():
    generator = two_nodes(CPTData({("x",): [1, 0], (None,): [0, 1]}, [1, 2]), num_func=1, categories=("x", None))
    data = generator.sample(elements=100, seed=0)
    assert (data["b"] == data["a"].map(lambda a: 2 if a is None else 1)).all()

    missing_row = two_nodes(CPTData({("F",): [1.0]}, [7]), num_func=1).sample(elements=50, seed=0)
    assert set(missing_row["b"]) == {7, None} and not any(isinstance(b, float) for b in missing_row["b"])


def test_observed_data_keeps_its_other_columns():
    generator = make_generator()
    observed = generator.sample(elements=5, seed=0).assign(id=range(5))
    for data in (generator.sample(observed_data=observed, interventions={"gender": lambda _: "F"}),
                 generator.counterfactual(observed, {"gender": lambda _: "F"})):
        assert data["id"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_datetime_parents(unit):
    days = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"])).astype(f"datetime64[{unit}]")
    table = CPTData({(days[0],): [1, 0], (days[1],): [0, 1]}, ["first", "second"])
    mechanism = ConditionalMechanismFromDict(table, num_func=1)
    assert mechanism.draw_samples(days.to_frame().to_numpy()).tolist() == ["first", "second"]


def test_root_mechanism_needs_a_table_without_parents():
    with pytest.raises(ValueError, match="PTData"):
        StochasticMechanismFromDict(CPTData({("x",): [1.0]}, ["y"]))


def test_learned_mechanisms(tmp_path):
    rng = np.random.default_rng(0)
    skills = [[["python", "sql"], ["nursing"], ["sql"]][i] for i in rng.integers(0, 3, 600)]
    job = ["dev" if "sql" in s else "nurse" for s in skills]
    wage = np.array([40.0 if j == "dev" else 30.0 for j in job]) + rng.normal(size=600)
    data = pd.DataFrame({"skills": skills, "job": job, "wage": wage, "city": rng.choice(["PI", "FI"], 600)})

    generator = CausalGenerator(nx.DiGraph([("skills", "job"), ("job", "wage"), ("job", "city")]))
    generator.custom_fit(data, {
        "skills": gcm.EmpiricalDistribution(),
        "job": List2NominalMechanism(),
        "wage": gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()),
        "city": gcm.ClassifierFCM(),
    }, seed=0)
    sample = generator.sample(elements=300, seed=0)
    assert ((sample["job"] == "dev") == sample["skills"].map(lambda s: "sql" in s)).mean() > 0.95

    devs = sample[sample["job"] == "dev"]
    new = generator.counterfactual(devs, {"job": lambda _: "nurse"}, seed=0)
    assert (devs["wage"] - new["wage"]).to_numpy() == pytest.approx(np.full(len(devs), 10), abs=0.5)

    generator.save_model(tmp_path / "models" / "model.pkl")
    loaded = CausalGenerator.load_model(tmp_path / "models" / "model.pkl")
    pd.testing.assert_frame_equal(loaded.sample(elements=300, seed=0), sample)


def test_auto_fit_is_reproducible():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    data = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(size=200)})
    samples = []
    for _ in range(2):
        generator = CausalGenerator(nx.DiGraph([("x", "y")]))
        generator.auto_fit(data, seed=0)
        samples.append(generator.sample(elements=50, seed=0))
    pd.testing.assert_frame_equal(*samples)


# ---------------------------------------------------------------- processing and files

def test_processing_replaces_or_adds_columns():
    data = pd.DataFrame({"x": ["['a', 'b']", "c"], "y": [1, 2]}, index=[7, 8])
    functions = FunctionApplying({
        "in_place": Str2ListProcessing(feature_name="x", apply_on=["x"], replace=True),
        "added": ReplacementProcessing(feature_name="z", apply_on=["y"], replace=False, origin=1, replacement=0),
    })
    result = functions.transform(data)
    assert result["x"].tolist() == [["a", "b"], ["c"]]
    assert result["y"].tolist() == [1, 2] and result["z"].tolist() == [0, 2]
    assert list(functions.transform(data, exclude=["added"]).columns) == ["y", "x"]
    assert functions.transform(data.iloc[:0]).empty


def test_models_are_not_shared_between_generators():
    graph = nx.DiGraph([("a", "b")])
    CausalGenerator(graph).custom_fit(None, {
        "a": StochasticMechanismFromDict(PTData({(): [1.0]}, ["x"])),
        "b": ConditionalMechanismFromDict(CPTData({("x",): [1.0]}, ["y"]), num_func=1)})
    assert not any(graph.nodes[node] for node in graph)


def test_save(tmp_path):
    generator = make_generator(skills_num=2)
    data = generator.sample_and_save(tmp_path / "out", "v1.0.json", elements=20, seed=0)
    assert pd.read_json(tmp_path / "out" / "v1.0.json")["skills"].tolist() == data["skills"].tolist()
    counts = json.loads((tmp_path / "out" / "v1.0_unique_values.json").read_text())
    assert sum(counts["skills"].values()) == 40
    assert "gender -> hours" in (tmp_path / "out" / "v1.0_graph.txt").read_text()
