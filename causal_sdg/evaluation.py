"""Compare a synthetic dataset with the original one."""

from typing import List, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from scipy.stats import ks_2samp

from ._sampling import seeded


def _is_list_column(column: Series) -> bool:
    return column.map(lambda value: isinstance(value, (list, tuple, dict, np.ndarray))).any()


def _frequencies(column: Series) -> Series:
    return column.value_counts(normalize=True, dropna=False)


def fidelity_report(original: DataFrame, synthetic: DataFrame, features: Optional[List[str]] = None) -> DataFrame:
    """
    Compare two datasets one column at a time.

    The distance depends on the type of the column:

    - categorical: total variation distance, half the sum of |p(v) - q(v)| over the values v;
    - list: total variation distance between the frequencies of the single items (for dictionaries, of the keys);
    - numeric: Kolmogorov-Smirnov statistic, the largest gap between the two cumulative distributions.

    All of them go from 0 (same distribution) to 1 (nothing in common). Two samples of the same population never
    reach 0: compare the result with the distance between two halves of the original data.
    Missing values count as a category in categorical columns and are ignored in the others.

    Parameters
    ----------
    features : list of str, optional
        Columns to compare. By default, all the columns that the two datasets share.

    Returns
    -------
    DataFrame
        One row per column, worst first, with: `type`, `distance`, `largest_gap` (the value whose frequency changed
        most) and `gap` (synthetic minus original frequency). For numeric columns the last two hold "mean" and the
        difference of the means.
    """
    if features is None:
        features = [column for column in original.columns if column in synthetic.columns]

    rows = []
    for feature in features:
        real, fake = original[feature], synthetic[feature]
        if _is_list_column(real) or _is_list_column(fake):
            kind, real, fake = "list", real.explode().dropna(), fake.explode().dropna()
        elif all(pd.api.types.is_numeric_dtype(c) and not pd.api.types.is_bool_dtype(c) for c in (real, fake)):
            kind, real, fake = "numeric", real.dropna(), fake.dropna()
        else:
            kind = "categorical"
        if real.empty or fake.empty:
            raise ValueError(f"Column '{feature}' has no values to compare.")

        if kind == "numeric":
            distance, worst, gap = ks_2samp(real, fake).statistic, "mean", fake.mean() - real.mean()
        else:
            gaps = _frequencies(fake).sub(_frequencies(real), fill_value=0)
            worst = gaps.abs().idxmax()
            distance, gap = gaps.abs().sum() / 2, gaps[worst]
        rows.append((feature, kind, float(distance), worst, float(gap)))

    report = DataFrame(rows, columns=["feature", "type", "distance", "largest_gap", "gap"]).set_index("feature")
    return report.sort_values("distance", ascending=False)


def two_sample_test(original_dataset: DataFrame, synthetic_dataset: DataFrame, features: List[str],
                    seed: int = None) -> dict:
    """
    Train a classifier to tell original rows from synthetic ones.

    If the two datasets follow the same joint distribution, the classifier can only guess and the test AUC is close to
    0.5. `fidelity_report` looks at single columns; this test also sees the relations between them.
    The columns must hold single values, not lists.
    """
    # imported here because LightGBM needs the OpenMP system library, which a fresh macOS does not have
    from lightgbm import LGBMClassifier
    from sklearn import metrics
    from sklearn.model_selection import GridSearchCV, train_test_split

    n_sample = min(len(original_dataset), len(synthetic_dataset))
    with seeded(seed):
        X = pd.concat([original_dataset[features].sample(n_sample),
                       synthetic_dataset[features].sample(n_sample)]).astype("category")
        y = np.repeat([0, 1], n_sample)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        param_grid = {
            "num_leaves": [10, 20, 30],
            "learning_rate": [0.01, 0.05, 0.1],
            "n_estimators": [10, 30, 100],
            "max_depth": [-1, 5, 10],
        }
        # n_jobs=1 for the model because GridSearchCV is already parallel
        classifier = LGBMClassifier(objective="binary", n_jobs=1, force_col_wise=True, verbose=-1)
        model = GridSearchCV(classifier, param_grid, cv=5, n_jobs=-1, scoring="f1").fit(X_train, y_train)

    results = {}
    for name, metric in (("Accuracy", metrics.accuracy_score), ("F1 score", metrics.f1_score),
                         ("AUC", metrics.roc_auc_score)):
        for split, X_split, y_split in (("train", X_train, y_train), ("test", X_test, y_test)):
            predicted = model.predict_proba(X_split)[:, 1] if name == "AUC" else model.predict(X_split)
            results[f"{name} {split}"] = float(metric(y_split, predicted))
    return results
