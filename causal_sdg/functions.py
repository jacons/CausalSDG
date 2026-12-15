"""Build and reshape probability distributions."""

from typing import Dict, Hashable, List, Union

import numpy as np
import pandas as pd
from numpy import ndarray
from pandas import DataFrame

from .cpt import CPTData


def make_dist_from_dataframe(data: DataFrame, X: Union[List[str], str], Y: str, marginal_on: str = None) -> CPTData:
    """
    Estimate P(Y | X) from the frequencies in a dataset.

    Parameters
    ----------
    data : DataFrame
        The dataset.
    X : str or list of str
        Parent columns. List them in alphabetical order, as DoWhy does.
    Y : str
        Child column. It may contain lists: each item counts as one observation.
    marginal_on : str, optional
        Parent to fall back on when a full configuration never occurs in the data. The fallback is P(Y | parent),
        estimated from the same dataset.

    Example
    -------
    >>> df = DataFrame({"job": ["dev", "dev", "cook"], "skills": [["sql", "java"], ["sql"], ["baking"]]})
    >>> table = make_dist_from_dataframe(df, X="job", Y="skills")
    >>> round(table.get_probability(("dev",), "sql"), 2)
    0.67
    """
    parents = [X] if isinstance(X, str) else list(X)
    pairs = data[parents + [Y]].explode(Y).dropna()
    counts = pd.crosstab(index=[pairs[p].to_numpy() for p in parents], columns=pairs[Y].to_numpy())
    rows = counts.div(counts.sum(axis=1), axis=0).to_numpy()
    keys = [key if isinstance(key, tuple) else (key,) for key in counts.index.tolist()]

    table = CPTData(dict(zip(keys, rows)), counts.columns.tolist())
    if marginal_on is not None:
        table.idx_feature = parents.index(marginal_on)
        table.marginalized_cpt = make_dist_from_dataframe(pairs, marginal_on, Y)  # same rows, so same categories
    return table


make_dist_from_dataframe2 = make_dist_from_dataframe  # former name


def exponential_tilting(dist: Union[ndarray, List[float]], lambda_: float) -> ndarray:
    """
    Shift probability mass along an ordered distribution.

    The new probabilities are proportional to `dist[i] * exp(-lambda_ * i)`. A positive `lambda_` moves mass towards
    the first categories, a negative one towards the last, and zero leaves the distribution unchanged.

    Example
    -------
    >>> exponential_tilting([0.5, 0.5], 1.0).round(2).tolist()
    [0.73, 0.27]
    """
    dist = np.asarray(dist, dtype=float)
    if not dist.any():
        return dist.copy()
    with np.errstate(divide="ignore"):
        log_weights = np.log(dist) - lambda_ * np.arange(len(dist))
    weights = np.exp(log_weights - log_weights.max())  # working with logs avoids overflow for large lambda_
    return weights / weights.sum()


def move_dist_mass(dist: Dict[Hashable, float], alpha: float) -> Dict[Hashable, float]:
    """`exponential_tilting` for a distribution written as {category: probability}."""
    return dict(zip(dist, exponential_tilting(list(dist.values()), alpha).tolist()))
