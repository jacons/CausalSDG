# CausalSDG

![CausalSDG: a causal graph where age, education and sector affect experience and skills, which affect seniority and salary](https://raw.githubusercontent.com/jacons/CausalSDG/main/assets/banner.png)

Generate synthetic tabular data from a causal graph.

You describe which variable causes which, and give each variable a probability table or a model learned from data.
CausalSDG draws new rows from that graph. Because the causes are explicit, you can also change one variable and see what
happens to the others, or put a known bias in the data and measure its effect on a ranking.

The package extends [DoWhy](https://www.pywhy.org/dowhy/) with mechanisms for categories and for columns that contain
lists, such as the skills in a CV. It is the code behind the paper
[Causal Synthetic Data Generation in Recruitment](https://arxiv.org/abs/2511.16204).

## Installation

You need Python 3.11, 3.12 or 3.13. DoWhy does not support 3.14 yet.

```bash
git clone https://github.com/jacons/CausalSDG.git
cd CausalSDG

conda create -n causal-sdg python=3.13
conda activate causal-sdg

pip install -e ".[notebook]"
```

`pip` reads the requirements from `pyproject.toml`. The `notebook` extra adds Jupyter, for the examples; leave it out if
you only need the library. If you do not use conda, replace the two conda lines with:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

On Windows, the same two commands are `py -3.13 -m venv .venv` and `.venv\Scripts\activate`.

**macOS.** `two_sample_test` uses LightGBM, which needs the OpenMP library: `brew install libomp`. The rest of the package
works without it.

To check the installation, run the tests:

```bash
pip install -e ".[test]"
pytest
```

To use the library in another project without cloning it:

```bash
pip install causalsdg-scm
```

The package is called `causalsdg-scm` on PyPI, and you import it as `causal_sdg`.

## Example

```python
import networkx as nx
from causal_sdg import (CausalGenerator, ConditionalMechanismFromDict, CPTData, PTData,
                        StochasticMechanismFromDict)

graph = nx.DiGraph([("gender", "hours")])

generator = CausalGenerator(graph)
generator.custom_fit(None, {  # None: the tables are given, there is no training data
    "gender": StochasticMechanismFromDict(PTData({(): [0.5, 0.5]}, ["woman", "man"])),
    "hours": ConditionalMechanismFromDict(
        CPTData({("woman",): [0.6, 0.4],
                 ("man",):   [0.2, 0.8]}, [20, 40]),
        num_func=1),  # one value per row; by default you get a list of about five
})

data = generator.sample(elements=1000, seed=42)

# what if everybody were a man?
do_man = generator.sample(elements=1000, interventions={"gender": lambda _: "man"}, seed=42)

# what if these same people were men?
as_men = generator.counterfactual(data, {"gender": lambda _: "man"}, seed=42)
```

When a node has several parents, write the keys of its table in **alphabetical order of the parent names**. DoWhy passes
them in that order.

## Notebooks

The [`example`](https://github.com/jacons/CausalSDG/tree/main/example) folder has five notebooks. Each one explains the mathematics next to the code.

| Notebook | Content |
|---|---|
| [1. Quickstart](https://github.com/jacons/CausalSDG/blob/main/example/01_quickstart.ipynb) | Graph, probability tables, sampling, interventions, lists |
| [2. Learning from data](https://github.com/jacons/CausalSDG/blob/main/example/02_learning_from_data.ipynb) | Tables estimated from a dataset, checks on the result |
| [3. Fairness in ranking](https://github.com/jacons/CausalSDG/blob/main/example/03_fairness_in_ranking.ipynb) | The experiment of the paper on a small scale |
| [4. Counterfactuals](https://github.com/jacons/CausalSDG/blob/main/example/04_counterfactuals.ipynb) | What would change for one candidate |
| [5. Large samples and saved models](https://github.com/jacons/CausalSDG/blob/main/example/05_large_samples_and_saved_models.ipynb) | Speed, saving a model, what the file reveals |

To open them, run `jupyter lab example`.

## What is in the package

| Task | Functions |
|---|---|
| Write a probability table | `PTData` (variable without parents), `CPTData` (variable with parents) |
| Estimate a table from data | `make_dist_from_dataframe` (variable with parents) |
| Generate a variable | `StochasticMechanismFromDict` (no parents), `ConditionalMechanismFromDict` (from a table), `List2NominalMechanism` (category from a list), any DoWhy mechanism |
| Fit the model | `CausalGenerator.custom_fit`, `CausalGenerator.auto_fit` |
| Generate data | `CausalGenerator.sample`, `CausalGenerator.counterfactual` |
| Add a bias to a table | `exponential_tilting`, `move_dist_mass` |
| Compare with the original data | `fidelity_report` (one column at a time), `two_sample_test` (all columns together) |
| Measure the fairness of a ranking | `demographic_parity`, `normalized_discounted_difference` |
| Clean or transform columns | `ShrinkFeatureProcessing`, `AgeProcessing`, `YearExpProcessing`, `ReplacementProcessing`, `Str2ListProcessing`, `RandomProficiency`, `ProcessingCompose` |
| Save | `CausalGenerator.save` (data), `CausalGenerator.save_model` and `load_model` (generator) |

To add your own mechanism for a variable with parents, extend both `CustomMechanism` and DoWhy's
`ConditionalStochasticModel`. Set `categories`, write `fit` (it can be empty) and write `probabilities`, which returns one
row of probabilities for each row of parents. `sample` and `counterfactual` then work with it. The docstring of
`CustomMechanism` has an example.

A generator learned from personal data can reveal that data. Read the last section of notebook 5 before you share one.

## Dataset

We used this code to generate the
[Synthetic Recruitment Dataset](https://www.kaggle.com/datasets/jaconsx/synthetic-job-offer-and-curricula) on Kaggle: job
offers and curricula with skills aligned to the ESCO taxonomy, under the CC BY-SA 4.0 license. The page describes the two
causal graphs. Notebook 2 downloads the curricula and learns a generator from them.

## Paper

Andrea Iommi, Antonio Mastropietro, Riccardo Guidotti, Anna Monreale, Salvatore Ruggieri.
*Causal Synthetic Data Generation in Recruitment.* AEQUITAS 2025: Workshop on Fairness and Bias in AI, co-located with
ECAI 2025, Bologna, Italy. [arXiv:2511.16204](https://arxiv.org/abs/2511.16204)

If you use this code or the dataset, please cite it:

```bibtex
@misc{iommi2025causal,
  title         = {Causal Synthetic Data Generation in Recruitment},
  author        = {Iommi, Andrea and Mastropietro, Antonio and Guidotti, Riccardo and Monreale, Anna and Ruggieri, Salvatore},
  year          = {2025},
  eprint        = {2511.16204},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {AEQUITAS 2025: Workshop on Fairness and Bias in AI, co-located with ECAI 2025}
}
```

## License

[MIT](https://github.com/jacons/CausalSDG/blob/main/LICENSE)
