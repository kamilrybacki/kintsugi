"""Writes the tables of the benchmark to a folder.

    python3 tables.py <folder> tune|exam

They come from PMLB, the Penn Machine Learning Benchmarks. Which ones take part follows from its index and the
rules below, not from a look at them. Those in `tune` are for trying this code out.
"""

import gzip
import io
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import yaml

INDEX = "https://raw.githubusercontent.com/EpistasisLab/pmlb/master/pmlb/all_summary_stats.tsv"
ABOUT = "https://raw.githubusercontent.com/EpistasisLab/pmlb/master/datasets/{0}/metadata.yaml"
TABLE = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz"
CACHE = os.environ.get("CACHE", "/tmp/nemalite-pmlb")

# At least this many rows, and at most this many columns and classes.
ROWS, COLUMNS, CLASSES = 1_000, 60, 10
# Nemalite was improved on these, or on others from the same generator.
TUNED_ON = ["banana", "phoneme", "segmentation", "wine_quality_white", "led7", "led24", "waveform_21", "waveform_40"]
# The same things described in several tables, or several tables from one generator. The first name counts.
SAME = [
    ["chess", "kr_vs_kp"],
    ["agaricus_lepiota", "mushroom"],
    ["allbp", "allhyper", "allhypo", "allrep", "dis"],
    ["mfeat_morphological", "mfeat_zernike"],
    ["GAMETES_Epistasis_2_Way_20atts_0.1H_EDM_1_1", "GAMETES_"],
]
# Rows to learn from and to be asked about, at most. At least three in ten are for asking.
LEARN, ASK = 3_000, 5_000
SPLITS = 3
# Categories that get a flag of their own. The rarer ones share one.
CATEGORIES = 20


def fetch(url, name):
    path = f"{CACHE}/{name}"
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(url, f"{path}.part")
        os.replace(f"{path}.part", path)
    return path


def names(part):
    index = pd.read_csv(fetch(INDEX, "index.tsv"), sep="\t")
    index = index[(index.task == "classification") & ~index.dataset.str.startswith("_deprecated_")]
    fits = (index.n_instances >= ROWS) & (index.n_features <= COLUMNS) & (index.n_classes <= CLASSES)
    found = sorted(index[fits].dataset)
    if part == "tune":
        return [name for name in found if name in TUNED_ON]
    copies = {name for first, *others in SAME for name in found for other in others if name.startswith(other)}
    copies -= {first for first, *_ in SAME}
    return [name for name in found if name not in copies and name not in TUNED_ON]


def load(name):
    """Inputs as numbers and flags, the class of each row, which inputs are flags, and which of them come from the
    same column. In a table with two classes, the rarer one is a yes."""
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
