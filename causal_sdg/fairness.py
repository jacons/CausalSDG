"""
Group fairness of a ranking.

Both metrics follow Section 4.2 of "Causal Synthetic Data Generation in Recruitment" (arXiv:2511.16204). Candidates are
ranked by decreasing score, and candidates with the same score share the same position.
"""

from typing import Sequence, Tuple

import numpy as np
from numpy import ndarray


def _positions(scores: Sequence[float], protected: Sequence[bool]) -> Tuple[ndarray, ndarray]:
    scores, protected = np.asarray(scores, dtype=float), np.asarray(protected)
    if scores.ndim != 1 or scores.shape != protected.shape:
        raise ValueError("scores and protected must be one-dimensional and have the same length.")
    if np.isnan(scores).any():
        raise ValueError("scores contains missing values.")
    if not np.isin(protected, [0, 1]).all():
        raise ValueError("protected must contain only True/False (or 1/0).")
    protected = protected.astype(bool)
    if protected.all() or not protected.any():
        raise ValueError("Both the protected and the unprotected group need at least one candidate.")

    # 1 + number of candidates with a higher score
    return 1 + np.searchsorted(np.sort(-scores), -scores, side="left"), protected


def _largest_sum(cutoffs: ndarray, weights: ndarray, n: int, n_protected: int) -> float:
    """Largest weighted sum of |share of protected in the first c positions - overall share| over all rankings."""
    best, previous = {0: 0.0}, 0  # protected candidates placed so far -> best partial sum
    for c, weight in zip(cutoffs, weights):
        following = {}
        for placed, total in best.items():
            # the terms are convex, so it is enough to add as few or as many protected candidates as possible
            for count in (max(placed, n_protected - (n - c)), min(placed + c - previous, n_protected)):
                value = total + weight * abs(count / c - n_protected / n)
                following[count] = max(value, following.get(count, 0.0))
        best, previous = following, c
    return max(best.values())


def demographic_parity(scores: Sequence[float], protected: Sequence[bool], k: int) -> float:
    """
    Demographic parity of the top k positions (equation 3 of the paper).

    DP = 1 - (P(position <= k | protected) - P(position <= k | unprotected))

    - 1: the two groups reach the top k with the same probability;
    - above 1, up to 2: the protected group is at a disadvantage;
    - below 1, down to 0: the unprotected group is at a disadvantage.

    The extremes 0 and 2 can occur only if a whole group fits in the top k.

    Example
    -------
    >>> demographic_parity(scores=[4, 3, 2, 1], protected=[False, False, True, True], k=2)
    2.0
    """
    if k < 1:
        raise ValueError("k must be at least 1.")
    position, protected = _positions(scores, protected)
    top = position <= k
    return float(1 - (top[protected].mean() - top[~protected].mean()))


def normalized_discounted_difference(scores: Sequence[float], protected: Sequence[bool],
                                     cutoffs: Sequence[int] = (5, 10, 15, 20)) -> float:
    """
    Normalised discounted difference, rND (equation 4 of the paper).

    For each cutoff i, take the share of protected candidates in the first i positions and its distance from their share
    among all the candidates. Sum the distances with weights 1 / log2(i) and divide by Z, the largest value the sum can
    take for these group sizes. 0 means proportional representation at each cutoff, 1 the most unbalanced ranking.
    rND does not say which group is at a disadvantage: use `demographic_parity` for that.

    Cutoffs larger than the number of candidates are ignored.

    Example
    -------
    >>> scores = range(20, 0, -1)
    >>> normalized_discounted_difference(scores, [True] * 10 + [False] * 10, cutoffs=[5, 10])
    1.0
    >>> normalized_discounted_difference(scores, [True, False] * 10, cutoffs=[10, 20])
    0.0
    """
    position, protected = _positions(scores, protected)
    n, n_protected = len(protected), protected.sum()
    i = np.array(sorted({c for c in cutoffs if c <= n}))
    if len(i) == 0 or i[0] < 2:
        raise ValueError("cutoffs must be at least 2, and at least one must not exceed the number of candidates.")

    share = n_protected / n
    top_share = np.array([protected[position <= c].mean() for c in i])
    weights = 1 / np.log2(i)
    z = _largest_sum(i, weights, n, n_protected)
    return float(weights @ np.abs(top_share - share) / z) if z > 0 else 0.0  # z = 0 if the only cutoff is n
