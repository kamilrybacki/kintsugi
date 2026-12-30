"""Writes the tables of the benchmark to a folder.

    python3 tables.py <folder> tune|exam

They come from PMLB, the Penn Machine Learning Benchmarks. Which ones take part follows from its index and the
rules below, not from a look at them. Those in `tune` are for improving Nemalite. The first exam is among them now.
"""

import gzip
import io
import os
import re
import sys
import urllib.request

import numpy as np
import pandas as pd
import yaml

INDEX = "https://raw.githubusercontent.com/EpistasisLab/pmlb/master/pmlb/all_summary_stats.tsv"
ABOUT = "https://raw.githubusercontent.com/EpistasisLab/pmlb/master/datasets/{0}/metadata.yaml"
TABLE = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz"
CACHE = os.environ.get("CACHE", "/tmp/nemalite-pmlb")

# At most this many columns and classes.
COLUMNS, CLASSES = 60, 10
# Tables with a class have at least this many rows, and those with a number to predict this many. There, the question is
# whether it's above the middle value, as in Grinsztajn et al., "Why do tree-based models still outperform deep
# learning on typical tabular data?" (2022).
WITH_CLASS, WITH_NUMBER = 200, 1_000
# The first exam had all tables with a class and at least this many rows. Nemalite was improved on them since.
FIRST = 1_000
# The same things described in several tables, or several tables from one generator. The first name counts.
SAME = [
    "chess|kr_vs_kp",
    "agaricus_lepiota|mushroom",
    "allbp|allhyper|allhypo|allrep|dis",
    "mfeat_morphological|mfeat_zernike",
    "GAMETES_.*",
    "satimage|294_satellite_image",
    "poker|1595_poker",
    "heart_disease_.*",
    "horse_colic_.*",
    "monk[123]",
    "spectf?",
    "[0-9]+_(cpu_act|cpu_small)",
    "[0-9]+_house_(8L|16H)",
    "[0-9]+_(fried|fri_c.*)",
    "[0-9]+_BNG_.*",
    "feynman_.*",
    "strogatz_.*",
]
# Rows to learn from and to be asked about, at most. At least three in ten are for asking.
LEARN, ASK = 3_000, 5_000
SPLITS = 3
# Of a small table, few rows are left for asking, so chance plays a larger part.
SPLITS_OF_SMALL = 10
# Categories that get a flag of their own. The rarer ones share one.
CATEGORIES = 20


def fetch(url, name):
    path = f"{CACHE}/{name}"
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(url, f"{path}.part")
        os.replace(f"{path}.part", path)
    return path


def index():
    """All tables that would be possible, with those first that have a class."""
    index = pd.read_csv(fetch(INDEX, "index.tsv"), sep="\t")
    index = index[~index.dataset.str.startswith("_deprecated_") & (index.n_features <= COLUMNS)]
    has_class = index.task == "classification"
    fits = np.where(has_class, (index.n_instances >= WITH_CLASS) & (index.n_classes <= CLASSES), index.n_instances >= WITH_NUMBER)
    return index[fits].assign(has_class=has_class).sort_values(["has_class", "dataset"], ascending=[False, True])


def names(part):
    found, seen = index(), set()
    is_first = found.has_class & (found.n_instances >= FIRST)
    # Whatever is like a table that Nemalite was improved on isn't new either.
    found = pd.concat([found[is_first], found[~is_first]])
    kept = []
    for table in found.itertuples():
        family = next((family for family in SAME if re.fullmatch(family, table.dataset)), table.dataset)
        if family not in seen:
            seen.add(family)
            kept.append((table.dataset, table.has_class and table.n_instances >= FIRST))
    return sorted(name for name, is_first in kept if is_first == (part == "tune"))


def load(name):
    """Inputs as numbers and flags, the class of each row, which inputs are flags, and which of them come from the
    same column. In a table with two classes, the rarer one is a yes."""
    has_class = index().set_index("dataset").has_class[name]
    with gzip.open(fetch(TABLE.format(name), f"{name}.tsv.gz")) as file:
        table = pd.read_csv(file, sep="\t")
    about = yaml.safe_load(open(fetch(ABOUT.format(name), f"{name}.yaml"), encoding="utf-8"))
    kinds = {feature["name"]: feature["type"] for feature in about["features"]}
    columns, is_flag, groups = [], [], []
    for column in table.columns.drop("target"):
        values = table[column]
        levels, before = values.value_counts().index, len(columns)
        if len(levels) == 2:
            columns.append(values == max(levels))
            is_flag.append(True)
        elif kinds.get(str(column)) == "categorical" and len(levels) > 2:
            shown = levels if len(levels) <= CATEGORIES else levels[: CATEGORIES - 1]
            columns.extend(values == level for level in shown)
            if len(shown) < len(levels):
                columns.append(~values.isin(shown))
            is_flag.extend([True] * (len(shown) + (len(shown) < len(levels))))
        elif len(levels) > 2:
            columns.append(values.fillna(values.median()))
            is_flag.append(False)
            if values.isna().any():
                columns.append(values.isna())
                is_flag.append(True)
        if len(columns) > before:
            groups.append(list(range(before, len(columns))))
    if not has_class:
        table.target = table.target > table.target.median()
    counts = table.target.value_counts()
    order = sorted(counts.index, key=lambda label: (-counts[label], label)) if len(counts) == 2 else sorted(counts.index)
    y = table.target.map({label: i for i, label in enumerate(order)})
    return np.column_stack([np.asarray(column, float) for column in columns]), y.to_numpy(int), is_flag, groups


def split(count, seed, learn=LEARN, ask=ASK):
    order = np.random.default_rng(seed).permutation(count)
    learn = min(learn, int(0.7 * count))
    return order[:learn], order[learn:] if ask is None else order[learn : learn + ask]


def write(path, x, y, is_flag, known):
    """`known` are the rows that say how large a number gets."""
    head = []
    for i, flag in enumerate(is_flag):
        low, high = known[:, i].min(), known[:, i].max()
        high = high if high > low else low + 1
        head.append(f"x{i}:flag" if flag else f"x{i}:{low:.9g}:{high:.9g}")
    out = io.StringIO()
    out.write(",".join([*head, "class"]) + "\n")
    for row, label in zip(x, y):
        out.write(",".join(f"{value:.9g}" for value in row) + f",{label}\n")
    open(path, "w", encoding="utf-8").write(out.getvalue())


def main(folder, part):
    os.makedirs(folder, exist_ok=True)
    about = []
    for name in names(part):
        x, y, is_flag, groups = load(name)
        columns = np.repeat(range(len(groups)), [len(group) for group in groups])
        np.savez_compressed(f"{folder}/{name}.npz", x=x, y=y, is_flag=is_flag, columns=columns)
        usual = np.bincount(y).max() / len(y)
        about.append([name, len(y), len(groups), len(is_flag), y.max() + 1, f"{100 * usual:.2f}"])
        print(*about[-1], flush=True)
    head = ["table", "rows", "columns", "inputs", "classes", "most_common"]
    pd.DataFrame(about, columns=head).to_csv(f"{folder}/about.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
