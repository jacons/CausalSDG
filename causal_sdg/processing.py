"""Column transformations applied before fitting or after sampling."""

import ast
import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame


def as_list(value: Any) -> List:
    """
    Read a value as a list.

    Lists, tuples and arrays are converted, strings holding a Python list are parsed, missing values become an empty
    list, and any other scalar becomes a one-element list.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [value]
        return list(parsed) if isinstance(parsed, (list, tuple)) else [value]
    return [] if pd.isna(value) else [value]


class ProcessingFunction(ABC):
    """
    A function that computes one column from one or more others, value by value.

    Parameters
    ----------
    feature_name : str
        Name of the new column.
    apply_on : list of str
        Columns passed to `transform`, in this order.
    replace : bool
        If True, the result takes the place (and the name) of the source column. Only valid with a single source.
    """

    def __init__(self, feature_name: str, apply_on: List[str], replace: bool):
        if len(apply_on) > 1 and replace:
            warnings.warn("replace=True needs a single source column: the new column will be added instead.")
            replace = False

        self.feature_name = feature_name
        self.apply_on = apply_on
        self.replace = replace

    @abstractmethod
    def transform(self, *args: Any) -> Any:
        """Compute the new value from one value of each column in `apply_on`."""


class FunctionApplying:
    """A named collection of processing functions. All of them read the columns of the original dataset."""

    def __init__(self, functions: Optional[Mapping[str, ProcessingFunction]] = None):
        self.functions: Dict[str, ProcessingFunction] = dict(functions or {})

    def transform(self, dataset: DataFrame, exclude: Optional[List[str]] = None) -> DataFrame:
        """
        Apply the functions and return a new dataset.

        `exclude` skips functions by their name in the collection or by their `feature_name`.
        """
        exclude = exclude or []
        active = [f for name, f in self.functions.items() if name not in exclude and f.feature_name not in exclude]
        if not active:
            return dataset.copy()

        # drop the sources first: feature_name may equal the column it replaces
        result = dataset.drop(columns=[f.apply_on[0] for f in active if f.replace])
        for f in active:
            name = f.apply_on[0] if f.replace else f.feature_name
            values = [f.transform(*args) for args in zip(*(dataset[c] for c in f.apply_on))]
            result[name] = pd.Series(values, index=dataset.index)
        return result
