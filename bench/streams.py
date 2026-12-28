"""Writes the streams of the benchmark to a folder, one CSV file each.

    python3 streams.py <folder> tune|exam

The first line names each input as `name:min:max` or `name:flag`, and the last column is the class. The streams
in `tune` were looked at while Nemalite was improved. Those in `exam` were not, until the numbers in the
documentation were measured.
"""

import csv
import io
import os
import random
import sys
import urllib.request

import numpy as np
from river import datasets
from river.datasets import synth

STREAMING = "https://raw.githubusercontent.com/scikit-multiflow/streaming-datasets/master"
TABLES = "https://raw.githubusercontent.com/jbrownlee/Datasets/master"
HALF = 1_500


def take(stream, count):
    return [(list(x.values()), y) for x, y in stream.take(count)]


def then(before, after):
    """The world changes from one row to the next."""
    return take(before, HALF) + take(after, HALF)


def ticket(rng, error_rate, users):
    x = [rng.uniform(0, 100), rng.uniform(0, 10_000), float(rng.random() < 0.5)]
    return x, x[0] > error_rate or (x[2] > 0.5 and x[1] > users)


def risk(rng, limit):
    x = [rng.uniform(0, 100), rng.uniform(0, 10_000), float(rng.random() < 0.5)]
    return x, x[0] / 100 + x[1] / 10_000 * (1.0 if x[2] else 0.3) > limit


def job(rng):
    network, megabytes, attempts = rng.randrange(3), rng.uniform(0, 500), rng.randrange(11)
    patience = [6, 1 if megabytes > 200 else 4, 4][network]
    if attempts > patience:
        answer = 2
    else:
        answer = int(network == 2 or (network == 1 and megabytes > 50))
    return [megabytes, attempts, *(float(network == i) for i in range(3))], answer


def signs(rng, codes):
    """Few different inputs that come again and again, and one in ten is recorded wrong."""
    x = [float(rng.random() < 0.5) for _ in range(6)]
    code = codes[int(sum(value * 2**i for i, value in enumerate(x[:4])))]
    return x, rng.randrange(4) if rng.random() < 0.1 else code


def download(name, url, count=None):
    path = f"/tmp/nemalite-bench-{name}.csv"
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return list(csv.reader(open(path, encoding="utf-8")))[:count]


def ordered(name, count=5_000):
    """A recorded stream in the order in which it was recorded."""
    rows = download(name, f"{STREAMING}/{name}.csv", count + 1)[1:]
    return [([float(value) for value in row[:-1]], int(float(row[-1]))) for row in rows]


def shuffled(name, answer, count=5_000):
    """A recorded table without an order that means anything. `answer` makes the class out of a row."""
    rows = download(name, f"{TABLES}/{name}.csv")
    rows = [answer([value.strip("'") for value in row]) for row in rows if row]
    random.Random(0).shuffle(rows)
    return [([float(value) for value in x], int(y)) for x, y in rows[:count]]


def tune(seed):
    rng = random.Random(seed)
    yield "ticket", [ticket(rng, 40, 2_500) if i < HALF else ticket(rng, 30, 4_000) for i in range(2 * HALF)]
    yield "risk", [risk(rng, 0.8) if i < HALF else risk(rng, 0.65) for i in range(2 * HALF)]
    yield "job", [job(rng) for _ in range(2 * HALF)]
    before = [rng.randrange(4) for _ in range(16)]
    after = [rng.randrange(4) if rng.random() < 0.3 else code for code in before]
    yield "signs", [signs(rng, before if i < HALF else after) for i in range(2 * HALF)]
    yield "sea", then(synth.SEA(variant=0, seed=seed, noise=0.1), synth.SEA(variant=3, seed=seed + 100, noise=0.1))
    yield "agrawal 1, 4", then(
        synth.Agrawal(classification_function=0, seed=seed), synth.Agrawal(classification_function=3, seed=seed + 100)
    )
    yield "rbf", take(synth.RandomRBF(seed_model=seed, seed_sample=seed, n_classes=2, n_features=6, n_centroids=12), 2 * HALF)
    # These were the first exam, in December 2026.
    if seed == 0:
        yield "electricity", ordered("elec")
        yield "weather", ordered("weather")
        yield "phishing", take(datasets.Phishing(), 1_250)
        yield "bananas", take(datasets.Bananas(), 5_300)
        segments = take(datasets.ImageSegments(), 2_310)
        random.Random(0).shuffle(segments)
        yield "segments", segments
    yield "sine", then(
        synth.Sine(classification_function=0, seed=seed), synth.Sine(classification_function=2, seed=seed + 100)
    )
    yield "mixed", then(
        synth.Mixed(classification_function=0, seed=seed), synth.Mixed(classification_function=1, seed=seed + 100)
    )
    yield "hyperplane", take(synth.Hyperplane(seed=seed, n_features=6, n_drift_features=4, mag_change=0.002), 2 * HALF)
    yield "agrawal 7, 2", then(
        synth.Agrawal(classification_function=6, seed=seed), synth.Agrawal(classification_function=1, seed=seed + 100)
    )
    yield "led", take(synth.LED(seed=seed, noise_percentage=0.1), 2 * HALF)


def staggered(stream):
    """Three questions with three answers each, as flags."""
    return [([float(value == option) for value in x for option in range(3)], int(y)) for x, y in stream]


def exam(seed):
    if seed == 0:
        yield "airlines", ordered("airlines")
        yield "covtype", ordered("covtype")
        yield "squares", ordered("moving_squares")
        yield "phoneme", shuffled("phoneme", lambda row: (row[:-1], row[-1]))
        yield "mammography", shuffled("mammography", lambda row: (row[:-1], row[-1] == "1"))
        yield "wine", shuffled("winequality-white", lambda row: (row[:-1], int(row[-1]) >= 6))
        yield "banknote", shuffled("banknote_authentication", lambda row: (row[:-1], row[-1]))
        yield "diabetes", shuffled("pima-indians-diabetes", lambda row: (row[:-1], row[-1]))
        yield "abalone", shuffled(
            "abalone", lambda row: ([*(row[0] == sex for sex in "MFI"), *row[1:-1]], int(row[-1]) >= 10)
        )
    yield "stagger", staggered(then(synth.STAGGER(0, seed=seed), synth.STAGGER(1, seed=seed + 100)))
    trees = [synth.RandomTree(seed_tree=seed + i, seed_sample=seed + i, n_num_features=6, n_cat_features=0) for i in (0, 100)]
    yield "trees", then(*trees)
    yield "waves", take(synth.Waveform(seed=seed), 2 * HALF)
    yield "clusters", take(
        synth.RandomRBFDrift(
            seed_model=seed, seed_sample=seed, n_classes=3, n_features=5, n_centroids=15, change_speed=0.001,
            n_drift_centroids=8,
        ),
        2 * HALF,
    )


def write(path, rows):
    x = np.array([[float(value) for value in row] for row, _ in rows])
    classes = sorted({y for _, y in rows})
    head = []
    for column, (low, high) in enumerate(zip(x.min(axis=0), x.max(axis=0))):
        is_flag = set(np.unique(x[:, column])) <= {0.0, 1.0}
        # Somebody who knows what a number means knows about how big it gets.
        head.append(f"x{column}:flag" if is_flag else f"x{column}:{low:.6g}:{max(high, low + 1e-6):.6g}")
    out = io.StringIO()
    out.write(",".join([*head, "class"]) + "\n")
    for row, (_, y) in zip(x, rows):
        out.write(",".join(f"{value:.7g}" for value in row) + f",{classes.index(y)}\n")
    open(path, "w", encoding="utf-8").write(out.getvalue())


if __name__ == "__main__":
    folder, part = sys.argv[1:]
    os.makedirs(folder, exist_ok=True)
    for seed in range(5):
        for name, rows in {"tune": tune, "exam": exam}[part](seed):
            write(f"{folder}/{name}.{seed}.csv", rows)
