"""Synthetic data generator built on a structural causal model."""

import json
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import cloudpickle
import networkx as nx
import numpy as np
import pandas as pd
from dowhy import gcm
from dowhy.gcm import StructuralCausalModel
from dowhy.gcm.auto import AssignmentQuality, assign_causal_mechanisms
from dowhy.gcm.causal_mechanisms import FunctionalCausalModel, StochasticModel
from dowhy.gcm.falsify import falsify_graph
from dowhy.graph import get_ordered_predecessors
from numpy import ndarray
from pandas import DataFrame

from ._sampling import seeded
from .causal_mechanisms import ConditionalMechanismFromDict, _object_array, counterfactual_values
from .processing import FunctionApplying

Mechanism = Union[StochasticModel, FunctionalCausalModel]
Interventions = Dict[str, Callable[[Any], Any]]


class CausalGenerator:
    """
    Generates tabular data from a causal graph.

    Each node of the graph is a column. `auto_fit` or `custom_fit` attach a causal mechanism to every node, then
    `sample` draws rows, `sample(interventions=...)` simulates do(X = x) and `counterfactual` answers
    "what would this row have been if...".

    Parameters
    ----------
    direct_graph : networkx.DiGraph
        Directed acyclic graph with the causal assumptions.
    pre_processing : FunctionApplying, optional
        Functions applied to the training data before fitting.
    post_processing : FunctionApplying, optional
        Functions applied to the generated data.
    """

    def __init__(self, direct_graph: nx.DiGraph, pre_processing: FunctionApplying = None,
                 post_processing: FunctionApplying = None):
        # DoWhy stores the mechanisms on the graph nodes: copy it so generators don't share them
        self.causal_model = StructuralCausalModel(direct_graph.copy())
        self.direct_graph = direct_graph
        self.pre_processing = pre_processing or FunctionApplying()
        self.post_processing = post_processing or FunctionApplying()

    # ------------------------------------------------------------------ fitting

    def apply_processing(self, dataset: DataFrame, processing: FunctionApplying,
                         exclude: List[str] = None) -> DataFrame:
        """Apply a collection of processing functions to a dataset and return the new dataset."""
        return processing.transform(dataset, exclude)

    def auto_fit(self, dataset: DataFrame, seed: int = None) -> Tuple:
        """
        Let DoWhy choose a mechanism for each node by cross-validation, then fit all of them.

        Returns the summary of the choice and the evaluation of the fitted model.
        """
        with seeded(seed):
            dataset = self.pre_processing.transform(dataset)
            summary = assign_causal_mechanisms(
                causal_model=self.causal_model,
                based_on=dataset[list(self.direct_graph.nodes)],
                quality=AssignmentQuality.BETTER,
                override_models=True,
            )
            evaluation = gcm.fit(self.causal_model, dataset, return_evaluation_summary=True)
        return summary, evaluation

    def custom_fit(self, dataset: Optional[DataFrame], causal_mechanisms: Dict[str, Mechanism],
                   return_evaluation_summary: bool = False, seed: int = None) -> Tuple:
        """
        Attach the given mechanisms and fit them.

        Parameters
        ----------
        dataset : DataFrame or None
            Training data. Pass None when all the mechanisms are probability tables and there is nothing to learn.
        causal_mechanisms : dict
            Mechanism of each node.
        return_evaluation_summary : bool
            Evaluate the fitted model. DoWhy cannot evaluate models with list-valued variables.

        Returns
        -------
        tuple
            None and the evaluation (None if not requested), to match the output of `auto_fit`.
        """
        if dataset is None:
            dataset = DataFrame(columns=list(self.direct_graph.nodes))

        for feature, mechanism in causal_mechanisms.items():
            self.causal_model.set_causal_mechanism(feature, mechanism)

        with seeded(seed):
            dataset = self.pre_processing.transform(dataset)
            gcm.fit(self.causal_model, dataset)
            return None, self.evaluate_causal_model(dataset) if return_evaluation_summary else None

    # ------------------------------------------------------------------ generation

    def sample(self, interventions: Interventions = None, observed_data: DataFrame = None, elements: int = None,
               apply_post_processing: bool = True, exclude_post_processing: List[str] = None,
               fill_missing: Literal["zero", "uniform"] = None, verbose: bool = None,
               seed: int = None) -> DataFrame:
        """
        Draw rows from the model.

        Parameters
        ----------
        interventions : dict, optional
            One function per intervened node. `{"X": lambda x: 1}` simulates do(X = 1) and `{"X": lambda x: x + 1}`
            shifts the value X would have had.
        observed_data : DataFrame, optional
            Rows to intervene on. The descendants of the intervened nodes are drawn again, the other columns stay as
            observed. Needs `interventions`.
        elements : int, optional
            Number of rows to draw. Ignored when `observed_data` is used.
        apply_post_processing : bool
            Whether to apply the post-processing functions.
        exclude_post_processing : list of str, optional
            Post-processing functions to skip.
        fill_missing : {"zero", "uniform"}, optional
            Overrides, for this call only, the `fill_missing` of all the `ConditionalMechanismFromDict` nodes.
        verbose : bool, optional
            Same, for `verbose`.
        seed : int, optional
            Makes the result reproducible. The global random state is restored afterwards.
        """
        if fill_missing not in (None, "zero", "uniform"):
            raise ValueError("fill_missing must be either 'zero' or 'uniform'.")
        if observed_data is not None and not interventions:
            warnings.warn("Since no interventions are provided, the observed_data will be ignored.")
            observed_data = None
        if observed_data is not None:
            if elements is not None:
                warnings.warn("Since observed_data is provided, the number of elements will be ignored.")
            elements = len(observed_data)
        if elements is None or elements < 1:
            raise ValueError("Provide elements >= 1, or a non-empty observed_data together with interventions.")

        overrides = {k: v for k, v in (("fill_missing", fill_missing), ("verbose", verbose)) if v is not None}
        mechanisms = [m for _, m in self.causal_model.graph.nodes(data="causal_mechanism")
                      if isinstance(m, ConditionalMechanismFromDict)]
        previous = [{k: getattr(m, k) for k in overrides} for m in mechanisms]
        for mechanism in mechanisms:
            vars(mechanism).update(overrides)

        try:
            with seeded(seed):
                data = self._propagate(elements, interventions or {}, observed_data)
                if apply_post_processing:
                    data = self.post_processing.transform(data, exclude_post_processing)
        finally:
            for mechanism, values in zip(mechanisms, previous):
                vars(mechanism).update(values)
        return data

    def counterfactual(self, observed_data: DataFrame, interventions: Interventions,
                       seed: int = None) -> DataFrame:
        """
        What each observed row would have been under the interventions, everything else being equal.

        `sample(observed_data=..., interventions=...)` draws the descendants again from scratch. Here the noise that
        produced each row is first inferred from the row itself (abduction) and then kept fixed, so a value changes
        only if the intervention gives a reason to change it.

        Categorical and set-valued nodes use the Gumbel-max model. Continuous nodes need an invertible DoWhy mechanism,
        such as an additive noise model. Pass rows drawn with `apply_post_processing=False` and without a `fill_missing`
        override: the model has to recognise the values.

        The data alone cannot confirm a counterfactual: other models with the same P(Y | parents) give other answers.
        """
        if len(observed_data) == 0:
            raise ValueError("observed_data must contain at least one row.")
        if not interventions:
            raise ValueError("Provide at least one intervention.")
        with seeded(seed):
            return self._propagate(len(observed_data), interventions, observed_data, counterfactual=True)

    def _propagate(self, n: int, interventions: Interventions, observed: Optional[DataFrame] = None,
                   counterfactual: bool = False) -> DataFrame:
        """
        Visit the nodes from causes to effects and compute one column for each.

        This replaces `gcm.draw_samples` and `gcm.interventional_samples`, which fail on list-valued columns.
        """
        graph = self.causal_model.graph
        missing = set(interventions) - set(graph.nodes)
        if missing:
            raise ValueError(f"Interventions on nodes that are not in the graph: {sorted(missing)}")
        if observed is not None and (missing := set(graph.nodes) - set(observed.columns)):
            raise ValueError(f"observed_data lacks the columns {sorted(missing)}")

        affected = set(interventions).union(*(nx.descendants(graph, node) for node in interventions))
        data = DataFrame(index=range(n)) if observed is None else observed.copy()

        for node in nx.topological_sort(graph):
            if observed is not None and node not in affected:
                continue
            mechanism = self.causal_model.causal_mechanism(node)
            parents = get_ordered_predecessors(graph, node)

            if (observed is not None and not parents) or (counterfactual and affected.isdisjoint(parents)):
                values = observed[node].to_numpy()  # nothing changed upstream
            elif not parents:
                values = mechanism.draw_samples(n)
            elif counterfactual:
                values = counterfactual_values(mechanism, observed[parents].to_numpy(), observed[node].to_numpy(),
                                               data[parents].to_numpy())
                if values is None:
                    raise TypeError(f"The mechanism of '{node}' ({type(mechanism).__name__}) does not support "
                                    "counterfactuals.")
            else:
                values = mechanism.draw_samples(data[parents].to_numpy())

            values = np.asarray(values).reshape(-1)
            if node in interventions:
                values = _object_array([interventions[node](value) for value in values])
            data[node] = _column(values, data.index)
        return data

    # ------------------------------------------------------------------ saving

    def sample_and_save(self, folder: Union[Path, str], name: str, add_file_info: bool = True,
                        **kwargs) -> DataFrame:
        """Call `sample(**kwargs)`, write the result with `save` and return it."""
        sdt = self.sample(**kwargs)
        self.save(sdt=sdt, folder=folder, name=name, add_file_info=add_file_info)
        return sdt

    def save(self, sdt: DataFrame, folder: Union[Path, str], name: str, add_file_info: bool = True) -> None:
        """
        Write a dataset to `<folder>/<name>.json`.

        With `add_file_info` it also writes `<name>_unique_values.json` (how often each value occurs; list items are
        counted one by one) and `<name>_graph.txt` (the edges of the causal graph).
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stem = name.removesuffix(".json")
        sdt.to_json(folder / f"{stem}.json", orient="records", indent=2)

        if add_file_info:
            counts = {}
            for col in sdt.columns:
                try:
                    counts[col] = {str(k): int(v) for k, v in sdt[col].explode().value_counts().items()}
                except TypeError:
                    warnings.warn(f"Column '{col}' holds values that cannot be counted: skipped.")

            (folder / f"{stem}_unique_values.json").write_text(
                json.dumps(counts, indent=2, ensure_ascii=False), encoding="utf-8")
            (folder / f"{stem}_graph.txt").write_text(
                "".join(f"{a} -> {b}\n" for a, b in self.direct_graph.edges()), encoding="utf-8")

    def save_model(self, path: Union[Path, str]) -> None:
        """
        Write the fitted generator to a file, so that others can sample from it without the training data.

        The file is not anonymous. Probability tables hold only frequencies, but `gcm.EmpiricalDistribution` stores
        the training column as it is, in row order, and some classifiers keep training rows too. Use tables if the
        data is confidential.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(cloudpickle.dumps(self))

    @classmethod
    def load_model(cls, path: Union[Path, str]) -> "CausalGenerator":
        """
        Read a generator written by `save_model`.

        Loading a pickle runs the code inside it: open only files you trust. Use the same package versions that wrote
        the file.
        """
        model = cloudpickle.loads(Path(path).read_bytes())
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__}.")
        return model

    # ------------------------------------------------------------------ checks

    def evaluate_causal_model(self, dataset: DataFrame):
        """Compare the fitted model with a dataset, using DoWhy's evaluation."""
        return gcm.evaluate_causal_model(self.causal_model, dataset,
                                         evaluate_causal_mechanisms=False,
                                         evaluate_invertibility_assumptions=False)

    def falsify(self, dataset: DataFrame, permutations: int, seed: int = None):
        """Test whether the data contradicts the graph, against `permutations` random node permutations."""
        with seeded(seed):
            return falsify_graph(self.direct_graph, n_permutations=permutations, data=dataset, plot_histogram=True)


def _column(values: ndarray, index: pd.Index) -> pd.Series:
    """Column with the narrowest type that keeps the values as they are."""
    if any(value is None for value in values):  # pandas would turn None into NaN, and integers into floats
        return pd.Series(values, index=index, dtype=object)
    return pd.Series(values, index=index).infer_objects()
