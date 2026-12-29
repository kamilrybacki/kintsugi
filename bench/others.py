"""What other methods make of the streams, one row at a time: answer, hear what was right, go on.

    python3 others.py <folder> <runs> [<method> ..]

River learns from every row. Everything from scikit-learn and LightGBM is trained again whenever there is a
twentieth more to learn from, but after 100 rows at the latest, on all rows so far or on the newest 500.
One forest gets the memory of Nemalite instead, see `compiler/src/services/forgetting.rs`. That tells how much
of the result is due to the memory and how much to the network.
"""

import glob
import os
import sys
import time
import warnings
from collections import defaultdict

os.environ["OMP_NUM_THREADS"] = "1"

import lightgbm
import numpy as np
from river import ensemble, forest, tree
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

BATCH = {
    "logistic regression": lambda: make_pipeline(MinMaxScaler(), LogisticRegression()),
    "network, scikit-learn": lambda: make_pipeline(MinMaxScaler(), MLPClassifier((16,), max_iter=300, random_state=0)),
    "decision tree": lambda: DecisionTreeClassifier(random_state=0),
    "random forest": lambda: RandomForestClassifier(random_state=0),
    "gradient boosting": lambda: HistGradientBoostingClassifier(random_state=0),
    "LightGBM": lambda: lightgbm.LGBMClassifier(random_state=0, verbose=-1, n_jobs=1),
}
ONLINE = {
    "Hoeffding tree": lambda: tree.HoeffdingAdaptiveTreeClassifier(seed=0),
    "adaptive random forest": lambda: forest.ARFClassifier(seed=0),
    "streaming random patches": lambda: ensemble.SRPClassifier(n_models=10, seed=0),
}


def retrained(make, x, y, window):
    said, model, at = np.zeros(len(y), int), None, 0
    while at < len(y):
        end = min(len(y), at + min(100, max(10, at // 20)))
        if model is not None:
            said[at:end] = model.predict(x[at:end])
        elif at:
            said[at:end] = np.bincount(y[:at]).argmax()
        at = end
        start = max(0, at - window) if window else 0
        if len(set(y[start:at])) > 1:
            model = make().fit(x[start:at], y[start:at])
    return said


def with_memory(make, try_out, x, y):
    """Looks as far back as Nemalite does, and is trained again when Nemalite is. `try_out` makes the ones that
    are only trained to find out how far back to look. Nemalite trains those for a shorter time, too."""
    said, model, window = np.zeros(len(y), int), None, 0
    last, wrong, expected, before, looked = 0, 0, None, (0, 0), (0, None)
    for at, right in enumerate(y):
        if model is not None:
            said[at] = model.predict(x[at : at + 1])[0]
        elif at:
            said[at] = np.bincount(y[:at]).argmax()
        wrong += said[at] != right
        count, since = at + 1, at + 1 - last
        likely = None if expected is None else expected * since
        surprised = since >= 5 and likely is not None and wrong > likely + 2 * max(likely, 1) ** 0.5 + 1
        patience = 3 if wrong == 0 and model is not None else 1
        if since < patience * max(10, window // 20) and not surprised:
            continue
        kept, error = count, None
        is_calm = likely is not None and wrong <= likely + max(likely, 1) ** 0.5 and 10 * count < 13 * looked[0]
        if is_calm and looked[1] is not None:
            kept, error = window + since, looked[1]
        elif count >= 40:
            size = min(100, max(10, count // 4))
            start = count - (min(size, max(20, 2 * since)) if surprised else size)
            halves = [count // 2**i for i in range(1, 12) if count // 2**i >= 20]
            now = [window + since] if 20 <= window + since < count else []
            half_of = np.random.default_rng(count).permutation(count - start) % 2
            tried = []
            for length in sorted({count, *halves, *now}, reverse=True):
                losses, faults = np.zeros(count - start), np.zeros(count - start)
                for half in range(2):
                    exam = start + np.flatnonzero(half_of == half)
                    lessons = np.setdiff1d(np.arange(count - length, count), exam)
                    one = try_out().fit(x[lessons], y[lessons])
                    chances = one.predict_proba(x[exam])
                    known = {label: i for i, label in enumerate(one.classes_)}
                    chance = [row[known[label]] if label in known else 0 for row, label in zip(chances, y[exam])]
                    losses[exam - start] = np.minimum(-np.log(np.maximum(chance, 1e-9)), 3)
                    faults[exam - start] = one.classes_[chances.argmax(axis=1)] != y[exam]
                tried.append((length, losses, faults.mean()))
            best = min(tried, key=lambda one: one[1].mean())[1]
            for length, losses, share in tried:
                gaps = losses - best
                tolerance = 0 if length > window + since else 0.5
                if gaps.mean() <= tolerance * gaps.std(ddof=1) / len(gaps) ** 0.5:
                    kept, error = length, share
                    break
            looked = (count, error)
        model, window = make().fit(x[count - kept : count], y[count - kept : count]), kept
        before = (before[0] + since, before[1] + wrong)
        expected = None if error is None else min(error, before[1] / before[0])
        before = tuple(value / 2 for value in before) if before[0] > 200 else before
        last, wrong = count, 0
    return said


def online(make, x, y):
    said, model = [], make()
    for row, right in zip(x.tolist(), y.tolist()):
        row = dict(enumerate(row))
        said.append(model.predict_one(row) or 0)
        model.learn_one(row, right)
    return np.array(said)


def main(folder, runs):
    methods = {name: lambda x, y, make=make: online(make, x, y) for name, make in ONLINE.items()}
    for name, make in BATCH.items():
        methods[name] = lambda x, y, make=make: retrained(make, x, y, None)
        methods[f"{name}, newest 500"] = lambda x, y, make=make: retrained(make, x, y, 500)
    methods["random forest, memory of Nemalite"] = lambda x, y: with_memory(
        BATCH["random forest"], lambda: RandomForestClassifier(30, random_state=0), x, y
    )
    if only := sys.argv[3:]:
        methods = {name: method for name, method in methods.items() if name in only}
    wrong, took = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for path in sorted(glob.glob(f"{folder}/*.csv")):
        stream, run, _ = os.path.basename(path).rsplit(".", 2)
        if int(run) >= runs:
            continue
        rows = np.loadtxt(path, delimiter=",", skiprows=1)
        x, y = rows[:, :-1], rows[:, -1].astype(int)
        for name, method in methods.items():
            started = time.time()
            wrong[name][stream].append(100 * np.mean(method(x, y) != y))
            took[name].append(time.time() - started)
    streams = list(next(iter(wrong.values())))
    print("method," + ",".join(streams) + ",mean,seconds")
    for name, results in wrong.items():
        means = [np.mean(results[stream]) for stream in streams]
        print(f"\"{name}\"," + ",".join(f"{value:.2f}" for value in [*means, np.mean(means), np.mean(took[name])]))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
