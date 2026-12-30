"""Writes the tables of the third exam to a folder.

    python3 rtables.py <folder> tune|exam

They come from Rdatasets, the data that packages for R bring along: medicine, farming, economics, sports and much
more. Nobody says there what the question is, so a rule does. Those in `tune` are for improving Nemalite. Which
package goes where is drawn by lot.
"""

import hashlib
import os
import re
import sys
import urllib.error
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import tables as pmlb

COMMIT = "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae"
HOME = f"https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/{COMMIT}"
# One package in three is for improving.
SHARES = {"tune": (0.0, 1 / 3), "exam": (1 / 3, 1.0)}
# So that no field counts more than all others: one package has 139 tables about farming.
OF_ONE_PACKAGE = 10
ROWS, CELLS = 200, 5_000_000
# Columns before categories become flags, and after that. TabPFN refuses more than 100.
COLUMNS, INPUTS = 60, 100
# At least this many columns to decide from.
FEWEST = 3
# The most common answer isn't more common than this, and no answer is rarer than that.
USUAL, RARE = 0.9, 0.02
# More rows than are needed. The largest table has a million.
KEPT = 20_000


def lot(text):
    """Between 0 and 1, and always the same for the same text."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) / 16**12


def index():
    found = pd.read_csv(pmlb.fetch(f"{HOME}/datasets.csv", "rdatasets.csv"))
    return found[(found.Rows >= ROWS) & (found.Cols.between(FEWEST + 2, COLUMNS)) & (found.Rows * found.Cols <= CELLS)]


def read(package, item):
    try:
        path = pmlb.fetch(f"{HOME}/csv/{package}/{item}.csv".replace(" ", "%20"), f"r-{package}-{item}.csv")
    except urllib.error.HTTPError:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = pd.read_csv(path, low_memory=False, encoding_errors="replace")
    return table.drop(columns=[column for column in table if column in ("rownames", "Unnamed: 0")])


def is_text(values):
    return pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values)


def tidy(table):
    """Numbers stay, dates become days, and everything else is a category. Names and row numbers go."""
    columns = {}
    for name in table:
        values = table[name]
        known = values.dropna()
        if known.nunique() < 2:
            continue
        if is_text(values):
            text = known.astype(str)
            if text.str.fullmatch(r"\d{4}-\d\d-\d\d.*").all():
                days = pd.to_datetime(text.str[:10], errors="coerce")
                values = ((days - pd.Timestamp("1970-01-01")).dt.days).reindex(values.index).astype(float)
                known = values.dropna()
                if known.nunique() < 2:
                    continue
            elif known.nunique() == len(known):
                continue
            else:
                columns[name] = text.reindex(values.index)
                continue
        whole = known.to_numpy(float)
        if len(whole) == len(values) and (whole == np.round(whole)).all() and (np.diff(whole) > 0).all():
            continue
        columns[name] = values.astype(float)
    return pd.DataFrame(columns)


def question(table):
    """The column to predict, and the class of each row. In this order: the last one with two values, the last category
    with up to ten, and whether the last number is above the middle."""
    rules = [
        lambda values: values if values.nunique() == 2 else None,
        lambda values: values if is_text(values) and values.nunique() <= pmlb.CLASSES else None,
        lambda values: (values > values.median()).where(values.notna()) if not is_text(values) and values.nunique() > 2 else None,
    ]
    for rule in rules:
        for name in reversed(table.columns):
            answers = rule(table[name])
            if answers is not None:
                shares = answers.value_counts(normalize=True)
                if len(shares) > 1 and shares.max() <= USUAL and shares.min() >= RARE:
                    return name, answers
    return None, None


def says_the_same(values, answers):
    """Whether this column is the question in other words."""
    pairs = pd.DataFrame({"a": values.astype(str), "b": answers.astype(str)}).drop_duplicates()
    return len(pairs) == pairs.a.nunique() == pairs.b.nunique()


def prepare(package, item):
    """As `load` in `tables.py`. `None` if the table doesn't fit."""
    table = read(package, item)
    if table is None or len(table) < ROWS:
        return None
    if len(table) > KEPT:
        table = table.sample(KEPT, random_state=0).reset_index(drop=True)
    table = tidy(table)
    marks = {fingerprint(table[name]) for name in table if not is_text(table[name])} - {None}
    name, answers = question(table)
    if name is None:
        return None
    asked = answers.notna()
    table, answers = table.drop(columns=name)[asked].reset_index(drop=True), answers[asked].reset_index(drop=True)
    if len(table) < ROWS:
        return None
    columns, is_flag, groups = [], [], []
    for column in table:
        values, before = table[column], len(columns)
        levels = values.value_counts().index
        if len(levels) < 2 or says_the_same(values, answers):
            continue
        if len(levels) == 2:
            columns.append(values == max(levels))
            is_flag.append(True)
        elif is_text(values):
            shown = levels if len(levels) <= pmlb.CATEGORIES else levels[: pmlb.CATEGORIES - 1]
            columns.extend(values == level for level in shown)
            if len(shown) < len(levels):
                columns.append(~values.isin(shown))
            is_flag.extend([True] * (len(columns) - len(is_flag)))
        else:
            columns.append(values.fillna(values.median()))
            is_flag.append(False)
        # A category that is missing has no flag set, unless there is only one.
        if values.isna().any() and (not is_text(values) or len(levels) == 2):
            columns.append(values.isna())
            is_flag.append(True)
        groups.append(list(range(before, len(columns))))
    if len(groups) < FEWEST or len(columns) > INPUTS:
        return None
    counts = answers.value_counts()
    order = sorted(counts.index, key=lambda label: (-counts[label], str(label)))
    y = answers.map({label: i for i, label in enumerate(order)}).to_numpy(int)
    return np.column_stack([np.asarray(column, float) for column in columns]), y, is_flag, groups, name, marks


def fingerprint(values):
    """Two tables with the same numbers in some column are the same table."""
    values = np.sort(np.asarray(values.dropna() if hasattr(values, "dropna") else values, float))
    if len(np.unique(values)) < 20:
        return None
    return hashlib.sha256(",".join(f"{value:.5g}" for value in values).encode()).hexdigest()[:16]


def known():
    """Fingerprints of all tables that have been looked at before."""
    marks = set()
    for part in ("tune", "exam"):
        for name in pmlb.names(part):
            x, _, is_flag, _ = pmlb.load(name)
            marks |= {fingerprint(x[:, i]) for i, flag in enumerate(is_flag) if not flag}
    return marks - {None}


def chosen(part):
    """Tables that fit, those in `tune` first, so that nothing in `exam` is like them."""
    found = index()
    found = found.assign(at=found.Package.map(lot), lot=(found.Package + "/" + found.Item).map(lot))
    found = found.sort_values(["at", "lot"])
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(read, found.Package, found.Item))
    names, marks, counts = set(), known(), {}
    for table in found.itertuples():
        # Titanic, titanic3 and titanic_train.
        short = re.match(r"[a-z]*", re.sub(r"[^a-z0-9]", "", table.Item.lower()))[0] or table.Item
        short = re.sub(r"(train|test|data|long|wide|full|raw)$", "", short) or short
        if counts.get(table.Package, 0) == OF_ONE_PACKAGE or short in names:
            continue
        ready = prepare(table.Package, table.Item)
        if ready is None or ready[-1] & marks:
            continue
        names.add(short)
        marks |= ready[-1]
        counts[table.Package] = counts.get(table.Package, 0) + 1
        low, high = SHARES[part]
        if low <= table.at < high:
            yield f"{table.Package}-{table.Item}", ready
        elif table.at >= high:
            return


def main(folder, part):
    os.makedirs(folder, exist_ok=True)
    about = []
    for name, (x, y, is_flag, groups, asked, _) in chosen(part):
        if np.abs(x).max() > np.finfo(np.float32).max:
            # Half of the methods refuse such numbers. There's one table like that, with constants of physics.
            continue
        columns = np.repeat(range(len(groups)), [len(group) for group in groups])
        np.savez_compressed(f"{folder}/{name}.npz", x=x, y=y, is_flag=is_flag, columns=columns)
        usual = np.bincount(y).max() / len(y)
        about.append([name, asked, len(y), len(groups), len(is_flag), y.max() + 1, f"{100 * usual:.2f}"])
    head = ["table", "asked", "rows", "columns", "inputs", "classes", "most_common"]
    pd.DataFrame(about, columns=head).to_csv(f"{folder}/about.csv", index=False)
    print(len(about), "tables")


if __name__ == "__main__":
    main(*sys.argv[1:])
