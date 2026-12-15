"""Random-number helpers shared by tables, mechanisms and the generator."""

import random
from contextlib import contextmanager
from typing import List, Optional, Sequence

import numpy as np
from numpy import ndarray


@contextmanager
def seeded(seed: Optional[int]):
    """
    Seed NumPy and `random` inside the block, then put the previous states back.

    DoWhy and scikit-learn draw from the global NumPy state, so a local Generator would not reach them.
    With `seed=None` the block leaves the random state alone.
    """
    if seed is None:
        yield
        return

    numpy_state, python_state = np.random.get_state(), random.getstate()
    np.random.seed(seed)
    random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


# Exponential race
# ----------------
# Give category j the arrival time A_j = E_j / p_j, with E_j ~ Exp(1) i.i.d. The first category to arrive is
# distributed as p, and the first k arrivals are k draws without replacement. Since -log(E_j) is a standard Gumbel
# variable, this is the Gumbel-max trick written without logarithms. The noise E does not depend on p, so the same
# noise can be replayed under other probabilities: that gives counterfactuals.

def race_winners(p: ndarray, noise: ndarray, sizes: ndarray) -> List[ndarray]:
    """
    First `sizes[i]` arrivals of each row, in order of arrival.

    p : (n, K) probabilities. noise : (n, K) exponential noise. sizes : (n,) number of winners wanted.
    Categories with probability zero never arrive, so a row may return fewer winners than requested.
    """
    sizes = np.minimum(sizes, np.count_nonzero(p, axis=1))
    largest = int(sizes.max(initial=0))
    if largest == 0:
        return [np.empty(0, dtype=int)] * len(p)

    with np.errstate(divide="ignore"):
        arrivals = np.where(p > 0, noise / p, np.inf)

    if largest == 1:
        order = arrivals.argmin(axis=1)[:, None]
    else:
        order = np.argpartition(arrivals, largest - 1, axis=1)[:, :largest]
        order = np.take_along_axis(order, np.take_along_axis(arrivals, order, axis=1).argsort(axis=1), axis=1)
    return [row[:size] for row, size in zip(order, sizes)]


def race_posterior_noise(p: ndarray, observed: Sequence[Sequence[int]]) -> ndarray:
    """
    Sample the noise of the race given its outcome.

    `observed[i]` lists the winners of row i in order of arrival. Replaying the returned noise under the same `p`
    gives back exactly `observed`.
    """
    noise = np.random.exponential(size=p.shape)
    for row, winners in enumerate(observed):
        time, mass = 0.0, 1.0
        arrivals = []
        for j in winners:
            # the next arrival among the remaining categories comes after an Exp(mass) waiting time
            time += np.random.exponential() / max(mass, p[row, j])
            mass -= p[row, j]
            arrivals.append(time)
        # everyone else arrives after the last winner: A_j = time + E_j / p_j
        noise[row] += p[row] * time
        noise[row, list(winners)] = p[row, list(winners)] * arrivals
    return noise
