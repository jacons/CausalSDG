"""Probability tables for categorical variables."""

import copy
import warnings
from typing import Dict, Hashable, List, Literal, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from numpy import ndarray
from pandas import DataFrame

from ._sampling import race_winners

Category = Union[str, int, float, bool]
FillMissing = Literal["zero", "uniform"]


class CPTData:
    """
    Conditional probability table P(Y | parents).

    Parameters
    ----------
    cpt : dict
        Maps each parent configuration (a tuple) to the probabilities of `y_categories`. A row must sum to 1, or be
        all zeros to say "no data for this configuration".
    y_categories : list
        Values of Y. Their types reach the generated data unchanged: integers stay integers.
    marginal_on : int, optional
        Position of one parent in the key. When a configuration is missing, the table falls back to
        P(Y | that parent), computed as the plain average of the matching rows.

    Example
    -------
    >>> table = CPTData({("F",): [0.6, 0.4], ("M",): [0.2, 0.8]}, y_categories=[20, 40])
    >>> table.get_probability(("F",), 20)
    0.6

    DoWhy passes the parents of a node in alphabetical order, so keys must follow that order too.
    """

    def __init__(self, cpt: Dict[Tuple[Hashable, ...], Union[ndarray, Sequence[float]]],
                 y_categories: Sequence[Category], marginal_on: int = None):
        self.cpt = {key: np.asarray(row, dtype=float) for key, row in cpt.items()}
        self.y_categories = list(y_categories)
        self._validate()

        self.idx_feature = marginal_on
        self.marginalized_cpt = None if marginal_on is None else self.marginal_on(marginal_on)

    def _validate(self) -> None:
        if not self.cpt:
            raise ValueError("The table has no rows.")
        if len(set(self.y_categories)) != len(self.y_categories):
            raise ValueError("y_categories contains duplicates.")

        for key, row in self.cpt.items():
            if not isinstance(key, tuple):
                raise ValueError(f"Keys must be tuples, got {key!r}. For a single parent write ({key!r},).")
            if len(key) != self.get_dim_input():
                raise ValueError(f"All keys must have the same length, but {key} differs from the first one.")
            if row.shape != (len(self.y_categories),):
                raise ValueError(f"Row {key} has shape {row.shape}, expected {len(self.y_categories)} probabilities.")
            if not (row >= 0).all():  # also catches NaN
                raise ValueError(f"Row {key} contains negative or missing probabilities.")
            if not (np.isclose(row.sum(), 1, rtol=0, atol=1e-8) or row.sum() == 0):
                raise ValueError(f"Row {key} sums to {row.sum()}, expected 1 (or 0 for no data).")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(cpt={self.cpt}, y_categories={self.y_categories})"

    def __str__(self) -> str:
        return self.to_dataframe().to_string()

    def __len__(self) -> int:
        return len(self.cpt)

    def copy(self) -> "CPTData":
        return copy.deepcopy(self)

    def get_dim_input(self) -> int:
        """Number of parent variables."""
        return len(next(iter(self.cpt)))

    def get_probability(self, X: Tuple, Y: Category) -> float:
        """P(Y | X). Raises KeyError if the configuration or the category is not in the table."""
        if X not in self.cpt:
            raise KeyError(f"Conditions '{X}' not found in the CPT.")
        if Y not in self.y_categories:
            raise KeyError(f"Category '{Y}' not found in y_categories.")
        return float(self.cpt[X][self.y_categories.index(Y)])

    def get_distribution(self, X: Tuple, fill_missing: FillMissing = "zero", verbose: bool = False) -> ndarray:
        """
        Probabilities of `y_categories` given X.

        If X is missing (or its row is all zeros) the marginal table is tried first, then `fill_missing` decides
        between a vector of zeros and a uniform distribution. `verbose` emits a warning for each fallback.
        """
        if fill_missing not in ("zero", "uniform"):
            raise ValueError("fill_missing must be either 'zero' or 'uniform'.")

        row = self.cpt.get(X)
        if row is not None and row.any():
            return row

        if self.marginalized_cpt is not None:
            if verbose:
                warnings.warn(f"{X} not found in the CPT, returning marginalized distribution on "
                              f"'{X[self.idx_feature]}'.")
            return self.marginalized_cpt.get_distribution((X[self.idx_feature],), fill_missing, verbose)

        if verbose:
            warnings.warn(f"{X} not found in the CPT, returning '{fill_missing}' vector.")
        size = len(self.y_categories)
        return np.full(size, 1 / size) if fill_missing == "uniform" else np.zeros(size)

    def marginal_on(self, idx_feature: int) -> "CPTData":
        """P(Y | parent at position `idx_feature`), giving the same weight to each matching row."""
        totals = {}
        for key, row in self.cpt.items():
            parent = (key[idx_feature],)
            totals[parent] = totals.get(parent, 0) + row
        return CPTData({k: row / (row.sum() or 1) for k, row in totals.items()}, self.y_categories)

    def sample(self, X: Tuple = (), elements: int = 1, fill_missing: FillMissing = "zero",
               verbose: bool = False) -> List[Category]:
        """Draw up to `elements` distinct categories given X."""
        if elements < 1:
            raise ValueError("elements must be greater than 0")
        p = self.get_distribution(X, fill_missing, verbose)[None, :]
        winners, = race_winners(p, np.random.exponential(size=p.shape), np.array([elements]))
        return [self.y_categories[j] for j in winners]

    def to_dataframe(self) -> DataFrame:
        """One row per parent configuration, one column per category."""
        index = pd.MultiIndex.from_tuples(self.cpt) if self.get_dim_input() else None
        return DataFrame(np.stack(list(self.cpt.values())), index=index, columns=self.y_categories)


class PTData(CPTData):
    """
    Probability table P(Y) for a variable without parents. The only key is the empty tuple.

    Example
    -------
    >>> PTData({(): [0.4, 0.6]}, y_categories=["horse", "cat"]).get_probability((), "cat")
    0.6
    """

    def __init__(self, cpt: Dict[Tuple, Union[ndarray, Sequence[float]]], y_categories: Sequence[Category]):
        super().__init__(cpt, y_categories)

    def _validate(self) -> None:
        super()._validate()
        if list(self.cpt) != [()]:
            raise ValueError("A PTData table must have the empty tuple () as its only key.")
        if not self.cpt[()].any():
            raise ValueError("The probabilities must sum to 1.")
