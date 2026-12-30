"""Measures everything about tables, and writes one line per result.

    python3 run.py <folder of tables.py> <folder for results> tables|labels|rows|limits|laws|third [<processes>]

What is there already isn't measured again, so it can be stopped at any time. `ONLY=Nemalite` leaves out everybody else.

tables  who gets how many answers wrong, after up to 3,000 rows
labels  the same after 50 to 700 rows, for tables with at least 1,000
rows    the same after 1,000 to 10,000 rows, for tables that have as many
limits  how often a limit of 5% for misses is broken on new rows, and what it costs
laws    how often a rule that all rows obeyed is broken for others
third   the same as `tables` for those of `rtables.py`, with up to 1,000 rows
"""

import csv
import glob
import itertools
import multiprocessing
import os
import sys
import tempfile

import numpy as np
from rivals import DEFAULT, METHODS, NEMALITE, SPACE, Fitted, loss_of, nemalite, rival
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tables import ASK, FIRST, SPLITS, SPLITS_OF_SMALL, split, write

QUICK = ["Nemalite", "logistic regression", "random forest", "LightGBM", "CatBoost"]
FEW = [50, 100, 200, 400, 700]
MANY = [1_000, 3_000, 10_000]
LIMIT, LIMIT_SPLITS = 0.05, 20
# Yeses among the rows that are asked about, so that the share of misses says something.
ENOUGH_YES = 300
# Rows that are asked about for a limit, at most. One table has a million.
ASK_FOR_LIMIT = 50_000
PROBES = 100_000
# Rows to learn from and to be asked about in the third exam. TabPFN was made for no more.
THIRD = (1_000, 1_000)


class Table:
    def __init__(self, folder, name):
        with np.load(f"{folder}/{name}.npz") as file:
            self.x, self.y, self.is_flag, self.columns = (file[key] for key in ("x", "y", "is_flag", "columns"))
        self.name, self.classes = name, int(self.y.max()) + 1

    def nemalite(self, learn, asks, **settings):
        """`asks` are inputs. Their classes don't matter."""
        with tempfile.TemporaryDirectory() as folder:
            paths = [f"{folder}/{i}.csv" for i in range(1 + len(asks))]
            known = self.x[learn]
            # The class of the last row says how many there are.
            write(paths[0], known, self.y[learn], self.is_flag, known)
            for path, ask in zip(paths[1:], asks):
                write(path, ask, np.zeros(len(ask), int), self.is_flag, known)
            return nemalite(paths[0], paths[1:], **settings)


def ask(table, method, learn, asks):
    """Probabilities for each class, seconds and bytes. The last ones only for Nemalite."""
    x, y = table.x[learn], table.y[learn]
    if method in NEMALITE:
        chances, details = table.nemalite(learn, [asks], **NEMALITE[method])
        if chances is None:
            raise RuntimeError(f"{table.name}: {details}")
        if chances.shape[1] < table.classes:
            # A class that none of the rows has.
            chances = np.pad(chances, ((0, 0), (0, table.classes - chances.shape[1])))
        return chances, details["seconds"], details["bytes"]
    return *rival(method, x, y, table.classes, asks), ""


def grade(chances, y):
    wrong = 100 * np.mean(chances.argmax(axis=1) != y)
    area = roc_auc_score(y, chances[:, 1]) if chances.shape[1] == 2 else ""
    return f"{wrong:.4f}", f"{loss_of(chances, y):.5f}", area and f"{area:.5f}"


def measure_tables(table):
    splits = SPLITS if len(table.y) >= FIRST else SPLITS_OF_SMALL
    for seed, method in itertools.product(range(splits), METHODS):
        yield (table.name, seed, method), lambda seed=seed, method=method: accuracy(table, seed, method, None)


def measure_labels(table):
    if len(table.y) < FIRST:
        return
    for seed, count, method in itertools.product(range(SPLITS), FEW, QUICK):
        yield (table.name, seed, count, method), lambda seed=seed, count=count, method=method: accuracy(
            table, seed, method, count
        )


def measure_rows(table):
    if len(table.y) < MANY[-1] / 0.7:
        return
    for seed, count, method in itertools.product(range(2), MANY, QUICK[:-1]):
        yield (table.name, seed, count, method), lambda seed=seed, count=count, method=method: accuracy(
            table, seed, method, count
        )


def splits_of_third(rows):
    return 2 if rows >= THIRD[0] else 3


def measure_third(table):
    def measure(seed, method):
        learn, asks = split(len(table.y), seed, *THIRD)
        chances, seconds, size = ask(table, method, learn, table.x[asks])
        return *grade(chances, table.y[asks]), f"{seconds:.4f}", size

    for seed, method in itertools.product(range(splits_of_third(len(table.y))), METHODS):
        yield (table.name, seed, method), lambda seed=seed, method=method: measure(seed, method)


def accuracy(table, seed, method, count):
    # The same rows are asked about, however many there are to learn from.
    learn, asks = split(len(table.y), seed, *([count] if (count or 0) > MANY[1] else []))
    chances, seconds, size = ask(table, method, learn[:count], table.x[asks])
    return *grade(chances, table.y[asks]), f"{seconds:.4f}", size


def most_misses(yes, limit):
    """As in `compiler/src/domain/certainty.rs`: with no more misses than this, it's 95% sure."""
    from scipy.stats import binom

    allowed = [misses for misses in range(int(limit * yes) + 1) if binom.cdf(misses, yes, limit) <= 0.05]
    return max(allowed, default=None)


def measure_limits(table):
    if table.classes != 2:
        return
    _, asks = split(len(table.y), 0, ask=ASK_FOR_LIMIT)
    if table.y[asks].sum() < ENOUGH_YES:
        return
    names = ["Nemalite", "Nemalite, on average"]
    names += [f"{name}, {how}" for name in ("random forest", "LightGBM", "logistic regression") for how in ("as many as allowed", "same margin")]
    for seed, name in itertools.product(range(LIMIT_SPLITS), names):
        yield (table.name, seed, name), lambda seed=seed, name=name: limit(table, seed, name)


def limit(table, seed, name):
    learn, asks = split(len(table.y), seed, ask=ASK_FOR_LIMIT)
    yes = table.y[asks] == 1
    if name.startswith("Nemalite"):
        more = {"ON_AVERAGE": "1"} if name.endswith("average") else {}
        chances, details = table.nemalite(learn, [table.x[asks]], **NEMALITE["Nemalite"], MISSES=str(LIMIT), **more)
        if chances is None:
            return "", "", details.replace(",", ";")[:120]
        said = chances[:, 1] > 0.5
    else:
        method, how = name.split(", ")
        x, y = table.x[learn], table.y[learn]
        seen = np.zeros(len(y))
        for lessons, exam in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
            seen[exam] = Fitted(DEFAULT[method], x[lessons], y[lessons], 2).chances(x[exam])[:, 1]
        scores = np.sort(seen[y == 1])
        misses = int(LIMIT * len(scores)) if how == "as many as allowed" else most_misses(len(scores), LIMIT)
        if misses is None:
            return "", "", "too few"
        said = Fitted(DEFAULT[method], x, y, 2).chances(table.x[asks])[:, 1] >= scores[misses]
    return f"{100 * np.mean(~said[yes]):.4f}", f"{100 * np.mean(said[~yes]):.4f}", ""


def find_law(x, y, is_flag):
    """The rule with one or two conditions that covers the most rows, all of which have the same answer."""
    conditions = []
    for i, flag in enumerate(is_flag):
        if flag:
            conditions += [(i, "is", 0.5, x[:, i] > 0.5), (i, "not", 0.5, x[:, i] < 0.5)]
            continue
        for value in np.unique(np.quantile(x[:, i], np.arange(1, 10) / 10)):
            conditions += [(i, ">=", value, x[:, i] >= value), (i, "<=", value, x[:, i] <= value)]
    covers = np.array([condition[3] for condition in conditions])
    best = (0, None)
    for answer in (0, 1):
        both = covers.astype(np.int32) @ covers.T.astype(np.int32)
        against = covers[:, y != answer].astype(np.int32) @ covers[:, y != answer].T.astype(np.int32)
        rows = np.where(against == 0, both, 0)
        # Two conditions for one input don't make a rule about two things.
        inputs = np.array([condition[0] for condition in conditions])
        rows[(inputs[:, None] == inputs) & ~np.eye(len(inputs), dtype=bool)] = 0
        one, two = np.unravel_index(rows.argmax(), rows.shape)
        if rows[one, two] > best[0]:
            best = (int(rows[one, two]), ([conditions[k][:3] for k in sorted({one, two})], answer))
    return best


def meets(x, conditions):
    fits = np.ones(len(x), bool)
    for i, kind, value in conditions:
        fits &= {"is": x[:, i] > 0.5, "not": x[:, i] < 0.5, ">=": x[:, i] >= value, "<=": x[:, i] <= value}[kind]
    return fits


def probes(table, conditions, seed):
    """Inputs that the rule is about. Each value has occurred in the table, but not together with the others."""
    rng, found, count = np.random.default_rng(seed), [], 0
    columns = [np.flatnonzero(table.columns == column) for column in np.unique(table.columns)]
    pools = []
    for column in columns:
        mine = [condition for condition in conditions if condition[0] in column]
        pools.append(np.flatnonzero(meets(table.x, mine)))
    x = np.empty((PROBES, table.x.shape[1]))
    for column, pool in zip(columns, pools):
        x[:, column] = table.x[rng.choice(pool, PROBES)][:, column]
    return x


def measure_laws(table):
    if table.classes != 2:
        return
    names = [name for name in METHODS if name != "Nemalite, 16"] + ["Nemalite, with the law"]
    for seed, name in itertools.product(range(SPLITS), names):
        yield (table.name, seed, name), lambda seed=seed, name=name: law(table, seed, name)


def law(table, seed, name):
    learn, asks = split(len(table.y), seed)
    x, y = table.x[learn], table.y[learn]
    rows, rule = find_law(x, y, table.is_flag)
    if rows < 50:
        return rows, "", "", "", ""
    conditions, answer = rule
    questions = np.vstack([table.x[asks], probes(table, conditions, seed)])
    words = {"is": "x{0}", "not": "!x{0}", ">=": "x{0}>={1:.9g}", "<=": "x{0}<={1:.9g}"}
    text = ",".join([*(words[kind].format(i, value) for i, kind, value in conditions), "yes" if answer else "no"])
    if name == "Nemalite, with the law":
        chances, details = table.nemalite(learn, [questions], **NEMALITE["Nemalite"], LAW=text)
        if chances is None:
            return rows, text.replace(",", " "), "", "", details.replace(",", ";")[:120]
    else:
        chances, _, _ = ask(table, name, learn, questions)
    said = chances.argmax(axis=1)
    wrong = 100 * np.mean(said[: len(asks)] != table.y[asks])
    broken = 100 * np.mean(said[len(asks) :] != answer)
    return rows, text.replace(",", " "), f"{wrong:.4f}", f"{broken:.5f}", ""


HEADS = {
    "tables": "table,split,method,wrong,loss,area,seconds,bytes",
    "third": "table,split,method,wrong,loss,area,seconds,bytes",
    "labels": "table,split,labels,method,wrong,loss,area,seconds,bytes",
    "rows": "table,split,labels,method,wrong,loss,area,seconds,bytes",
    "limits": "table,split,method,missed,alarms,refused",
    "laws": "table,split,method,rows,law,wrong,broken,refused",
}


def work(job):
    folder, what, name, done = job
    table = Table(folder, name)
    results = []
    for key, measure in globals()[f"measure_{what}"](table):
        if tuple(map(str, key)) not in done and key[-1].startswith(os.environ.get("ONLY", "")):
            results.append([*key, *measure()])
    return name, results


def main(folder, out, what, processes=2):
    os.makedirs(out, exist_ok=True)
    path, head = f"{out}/{what}.csv", HEADS[what].split(",")
    known = list(csv.reader(open(path, encoding="utf-8")))[1:] if os.path.exists(path) else []
    if not known:
        open(path, "w", encoding="utf-8").write(HEADS[what] + "\n")
    keys = head.index("method") + 1
    done = {tuple(row[:keys]) for row in known}
    names = sorted(os.path.basename(path)[:-4] for path in glob.glob(f"{folder}/*.npz"))
    with multiprocessing.Pool(int(processes)) as pool, open(path, "a", encoding="utf-8", newline="") as file:
        for name, results in pool.imap_unordered(work, [(folder, what, name, done) for name in names]):
            csv.writer(file, lineterminator="\n").writerows(results)
            file.flush()
            print(what, name, len(results), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
