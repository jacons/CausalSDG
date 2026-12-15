"""Causal mechanisms for categorical and set-valued variables."""

import copy
import inspect
import numbers
from abc import abstractmethod
from typing import Any, Callable, List, Optional, Union

import numpy as np
import pandas as pd
from dowhy import gcm
from dowhy.gcm.causal_mechanisms import (
    ClassifierFCM,
    ConditionalStochasticModel,
    InvertibleFunctionalCausalModel,
    StochasticModel,
)
from numpy import ndarray
from sklearn.preprocessing import MultiLabelBinarizer

from ._sampling import race_posterior_noise, race_winners
from .cpt import CPTData, FillMissing, PTData
from .processing import as_list

NumFunc = Union[Callable[[], int], Callable[[Any], int], int, None]

# ponytail: fixed budget of noise cells (rows x categories) held in memory at once, about 40 MB
_MAX_CELLS = 5_000_000


def _object_array(values: List) -> ndarray:
    """1-D object array. np.asarray would turn lists into a second axis and mix types into strings."""
    array = np.empty(len(values), dtype=object)
    array[:] = values
    return array


def _default_size() -> int:
    return max(1, round(np.random.normal(loc=5, scale=1)))


class CustomMechanism:
    """
    Base class for mechanisms that pick one or more categories according to P(Y | parents).

    To write a mechanism for a node with parents, extend this class together with DoWhy's `ConditionalStochasticModel`,
    set `categories` and implement `fit` and `probabilities`. Sampling and counterfactuals then work.

    Parameters
    ----------
    num_func : int or callable, optional
        How many distinct categories to draw for each row. A callable takes no argument and returns a non-negative
        integer. (A callable with one argument also works and receives None.) With None, the number comes from a
        normal distribution with mean 5 and standard deviation 1, rounded and never below 1.
    return_always_list : bool
        With `num_func=1` the mechanism returns single values; set this to True to get one-element lists.
        For any other `num_func` the values are always lists.

    A row with no possible category gives an empty list, or None when the mechanism returns single values.

    Example
    -------
    >>> class PartTime(CustomMechanism, ConditionalStochasticModel):
    ...     '''The probability of part-time work grows with the number of children.'''
    ...     categories = ["part", "full"]
    ...
    ...     def fit(self, X, Y):
    ...         pass
    ...
    ...     def probabilities(self, parent_samples):
    ...         part = 1 - 0.8 ** (1 + parent_samples[:, 0].astype(float))
    ...         return np.column_stack([part, 1 - part])
    >>> PartTime(num_func=1).probabilities(np.array([[0], [1]])).round(2).tolist()
    [[0.2, 0.8], [0.36, 0.64]]
    """

    categories: List

    def __init__(self, num_func: NumFunc = None, return_always_list: bool = False):
        if isinstance(num_func, numbers.Integral):
            if num_func <= 0:
                raise ValueError("num_func must be a positive integer")
            num_func = int(num_func)
        elif num_func is None:
            num_func = _default_size
        elif not callable(num_func):
            raise TypeError("num_func must be an integer, a callable or None")

        self.num_func = num_func
        self.return_always_list = return_always_list

    @abstractmethod
    def probabilities(self, parent_samples: ndarray) -> ndarray:
        """Matrix (n, K): probability of each of the K `categories` for each of the n rows of parents."""

    def draw_samples(self, parent_samples: ndarray) -> ndarray:
        """Draw one value (or one list) for each row of `parent_samples`."""
        def draw(rows: slice) -> List[ndarray]:
            p = self.probabilities(parent_samples[rows])
            return race_winners(p, np.random.exponential(size=p.shape), self._sizes(len(p)))

        return self._decode(self._in_chunks(draw, len(parent_samples)))

    def counterfactual(self, parent_samples: ndarray, observed: ndarray, new_parents: ndarray) -> ndarray:
        """
        Values `observed` would have taken under `new_parents`, given that they occurred under `parent_samples`.

        The noise behind each observed value is sampled from its posterior and replayed with the new probabilities
        (Gumbel-max model, Oberst and Sontag, 2019). Lists are read as ordered: first drawn, first listed. A list keeps
        its length; with a callable `num_func` this holds also when the old parents allowed too few categories.
        """
        position = {category: j for j, category in enumerate(self.categories)}
        encoded = []
        for value in observed:
            items = as_list(value) if isinstance(value, (list, tuple, ndarray)) or self._returns_lists else [value]
            items = [item for item in items if item is not None and item == item]  # NaN != NaN
            unknown = [item for item in items if item not in position]
            if unknown:
                raise ValueError(f"Unknown categories in the observed data: {unknown[:5]}")
            if len(set(items)) != len(items):
                raise ValueError(f"The observed list {items} contains duplicates.")
            encoded.append([position[item] for item in items])

        def replay(rows: slice) -> List[ndarray]:
            p, winners = self.probabilities(parent_samples[rows]), encoded[rows]
            if any((p[i, w] == 0).any() for i, w in enumerate(winners) if w):
                raise ValueError("Some observed values have probability zero given their observed parents, "
                                 "so this model cannot explain them.")
            sizes = np.array([len(w) for w in winners], dtype=int)
            if isinstance(self.num_func, int):
                # rows that used up all the possible categories may have wanted more
                sizes = np.where(sizes == np.count_nonzero(p, axis=1), self.num_func, sizes)
            return race_winners(self.probabilities(new_parents[rows]), race_posterior_noise(p, winners), sizes)

        return self._decode(self._in_chunks(replay, len(observed)))

    def clone(self):
        """Independent copy, as DoWhy requires."""
        return copy.deepcopy(self)

    @property
    def _returns_lists(self) -> bool:
        return self.return_always_list or self.num_func != 1

    def _sizes(self, n: int) -> ndarray:
        if isinstance(self.num_func, int):
            return np.full(n, self.num_func)

        args = (None,) if inspect.signature(self.num_func).parameters else ()
        sizes = np.array([int(self.num_func(*args)) for _ in range(n)], dtype=int)
        if (sizes < 0).any():
            raise ValueError("num_func must return a non-negative integer")
        return sizes

    def _in_chunks(self, func: Callable[[slice], List[ndarray]], n: int) -> List[ndarray]:
        step = max(1, _MAX_CELLS // max(1, len(self.categories)))
        return [winners for start in range(0, n, step) for winners in func(slice(start, start + step))]

    def _decode(self, winners: List[ndarray]) -> ndarray:
        if self._returns_lists:
            return _object_array([[self.categories[j] for j in row] for row in winners])
        return _object_array([self.categories[row[0]] if len(row) else None for row in winners])


class _TableMechanism(CustomMechanism):
    """Shared part of the mechanisms that read their probabilities from a table."""

    fill_missing: FillMissing = "zero"
    verbose: bool = False
    table: CPTData

    @property
    def categories(self) -> List:
        return self.table.y_categories

    def probabilities(self, parent_samples: ndarray) -> ndarray:
        if parent_samples.dtype.kind == "M":  # tolist() would turn datetimes into integers
            parent_samples = pd.DataFrame(parent_samples).astype(object).to_numpy()
        keys = [tuple(row) for row in parent_samples.tolist()]
        try:
            rows = {key: i for i, key in enumerate(dict.fromkeys(keys))}
        except TypeError:
            raise TypeError("A probability table needs parents with single values, but one parent holds lists. "
                            "List2NominalMechanism accepts a list-valued parent.") from None
        distributions = np.stack([self.table.get_distribution(key, self.fill_missing, self.verbose) for key in rows])
        return distributions[[rows[key] for key in keys]]


class StochasticMechanismFromDict(_TableMechanism, StochasticModel):
    """
    Mechanism for a root node: draws from a probability table P(Y).

    Example
    -------
    >>> gender = StochasticMechanismFromDict(PTData({(): [0.5, 0.5]}, ["F", "M"]))
    >>> set(gender.draw_samples(100)) <= {"F", "M"}
    True
    """

    def __init__(self, pt_data: PTData, num_func: NumFunc = 1, return_always_list: bool = False):
        super().__init__(num_func, return_always_list)
        if pt_data.get_dim_input() != 0:
            raise ValueError("A node without parents needs a PTData table.")
        self.table = pt_data

    def fit(self, X: ndarray) -> None:
        """Nothing to learn: the table is given."""

    def draw_samples(self, num_samples: int) -> ndarray:
        return super().draw_samples(np.empty((num_samples, 0)))


class ConditionalMechanismFromDict(_TableMechanism, ConditionalStochasticModel):
    """
    Mechanism for a node with parents: draws from a conditional table P(Y | parents).

    Parameters
    ----------
    cpt_data : CPTData
        The table. Keys list the parents in alphabetical order, which is how DoWhy passes them.
    num_func, return_always_list
        See `CustomMechanism`.
    fill_missing : {"zero", "uniform"}
        What to do with a parent configuration that has no row: draw nothing, or draw uniformly.
    verbose : bool
        Emit a warning for each missing configuration.

    Example
    -------
    >>> hours = CPTData({("F",): [0.6, 0.4], ("M",): [0.2, 0.8]}, y_categories=[20, 40])
    >>> mechanism = ConditionalMechanismFromDict(hours, num_func=1)
    >>> set(mechanism.draw_samples(np.array([["F"], ["M"]]))) <= {20, 40}
    True
    """

    def __init__(self, cpt_data: CPTData, num_func: NumFunc = None, return_always_list: bool = False,
                 fill_missing: FillMissing = "zero", verbose: bool = False):
        super().__init__(num_func, return_always_list)
        if fill_missing not in ("zero", "uniform"):
            raise ValueError("fill_missing must be either 'zero' or 'uniform'.")

        self.table = cpt_data
        self.fill_missing = fill_missing
        self.verbose = verbose

    def fit(self, X: ndarray, Y: ndarray) -> None:
        """Nothing to learn: only checks that the table has one key entry per parent."""
        if X.shape[1] != self.table.get_dim_input():
            raise ValueError(f"The node has {X.shape[1]} parents but the table keys have "
                             f"{self.table.get_dim_input()} entries.")


class List2NominalMechanism(CustomMechanism, ConditionalStochasticModel):
    """
    Learns P(Y | X) when the only parent X is a list (for instance skills) and Y is a category.

    Each list becomes a binary vector with one position per known item, and a classifier
    (`gcm.ClassifierFCM`, histogram gradient boosting) estimates the class probabilities. Y must contain strings.

    Example
    -------
    X = [[["Python", "SQL"]], [["Java", "C++"]]], Y = ["Data Scientist", "Software Engineer"]
    """

    def __init__(self, num_func: NumFunc = 1, return_always_list: bool = False):
        super().__init__(num_func, return_always_list)
        self.X_list_encoder = MultiLabelBinarizer()
        self.cls = gcm.ClassifierFCM()

    def fit(self, X: ndarray, Y: ndarray) -> None:
        if X.shape[1] != 1:
            raise ValueError(f"List2NominalMechanism needs exactly one parent, got {X.shape[1]}.")
        self.cls.fit(self.X_list_encoder.fit_transform([as_list(x) for x in X[:, 0]]), Y.reshape(-1))
        self.categories = list(self.cls.classifier_model.classes)

    def probabilities(self, parent_samples: ndarray) -> ndarray:
        return self.cls.estimate_probabilities(
            self.X_list_encoder.transform([as_list(x) for x in parent_samples[:, 0]]))

    def clone(self):
        return List2NominalMechanism(self.num_func, self.return_always_list)


class _Classifier(CustomMechanism):
    """Adapter that gives a fitted DoWhy classifier the counterfactuals of `CustomMechanism`."""

    def __init__(self, model: ClassifierFCM):
        super().__init__(num_func=1)
        self.probabilities = model.estimate_probabilities
        self.categories = list(model.classifier_model.classes)


def counterfactual_values(mechanism: Any, parents: ndarray, observed: ndarray,
                          new_parents: ndarray) -> Optional[ndarray]:
    """Counterfactual values of one node, or None if the mechanism does not define them."""
    if isinstance(mechanism, ClassifierFCM):
        mechanism = _Classifier(mechanism)
    if hasattr(mechanism, "counterfactual"):
        return mechanism.counterfactual(parents, observed, new_parents)
    if isinstance(mechanism, InvertibleFunctionalCausalModel):
        return mechanism.evaluate(new_parents, mechanism.estimate_noise(observed, parents))
    return None
