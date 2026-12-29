"""Writes the streams of the benchmark to a folder, one CSV file each.

    python3 streams.py <folder> tune|exam

The first line names each input as `name:min:max` or `name:flag`, and the last column is the class. The streams
in `tune` were looked at while Nemalite was improved. Those in `exam` were not, until the numbers in the
documentation were measured.
"""

import csv
import io
import math
import os
import random
import sys
import urllib.request

import numpy as np
from river import datasets
from river.datasets import synth
from sklearn.datasets import make_classification, make_moons

STREAMING = "https://raw.githubusercontent.com/scikit-multiflow/streaming-datasets/master"
TABLES = "https://raw.githubusercontent.com/jbrownlee/Datasets/master"
MORE = "https://raw.githubusercontent.com/selva86/datasets/master"
EXAMPLES = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master"
TELEPHONE = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
HOUSES = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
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


def spirals(rng):
    """Two arms wound around each other, which is hard for a network with one layer."""
    way, arm = rng.random(), rng.randrange(2)
    angle, radius = 3.5 * math.pi * way + arm * math.pi, 0.1 + 0.9 * way
    return [radius * math.cos(angle) + rng.gauss(0, 0.02), radius * math.sin(angle) + rng.gauss(0, 0.02)], arm


def staggered(stream):
    """Three questions with three answers each, as flags."""
    return [([float(value == option) for value in x for option in range(3)], int(y)) for x, y in stream]


def second_exam(seed):
    """Was an exam once, in December 2026, and has been looked at since."""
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


def tune(seed):
    yield from second_exam(seed)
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
    yield "spirals", [spirals(rng) for _ in range(2 * HALF)]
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


def table(name, url, answer, order=None, count=5_000, step=1, delimiter=","):
    """A recorded table with names for its columns. `answer` makes inputs and class out of a row, or None if
    something is missing. Shuffled, unless there is an `order` that means something."""
    path = f"/tmp/nemalite-bench-{name}.csv"
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter=delimiter))
    if order:
        rows.sort(key=order)
    rows = [row for row in map(answer, rows) if row]
    if not order:
        random.Random(0).shuffle(rows)
    return [([float(value) for value in x], int(y)) for x, y in rows[::step][:count]]


def bank(row):
    numbers = "age campaign pdays previous emp.var.rate cons.price.idx cons.conf.idx euribor3m nr.employed".split()
    flags = [row[name] == "yes" for name in ("default", "housing", "loan")]
    return [*(row[name] for name in numbers), *flags, row["contact"] == "cellular"], row["y"] == "yes"


def taxi(row):
    if not row["payment"]:
        return None
    hour = int(row["pickup"][11:13])
    x = [row["passengers"], row["distance"], row["fare"], row["tolls"], hour, row["color"] == "yellow"]
    return x, row["payment"] == "credit card"


def churn(row):
    numbers = "CreditScore Age Tenure Balance NumOfProducts HasCrCard IsActiveMember EstimatedSalary".split()
    places = [row["Geography"] == place for place in ("France", "Germany")]
    return [*(row[name] for name in numbers), row["Gender"] == "Male", *places], row["Exited"]


def telephone(row):
    if not row["TotalCharges"].strip():
        return None
    flags = [row[name] == "Yes" for name in ("Partner", "Dependents", "PhoneService", "PaperlessBilling")]
    flags += [row["InternetService"] == "Fiber optic", row["Contract"] == "Month-to-month", row["Contract"] == "Two year"]
    numbers = [row[name] for name in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")]
    return [*numbers, *flags], row["Churn"] == "Yes"


def house(row):
    if not row["total_bedrooms"]:
        return None
    return list(row.values())[:8], float(row["median_house_value"]) > 200_000


def diamond(row):
    return [row[name] for name in "carat depth table x y z".split()], float(row["price"]) > 2_401


def income(row):
    x = [row[0], row[4], row[10], row[11], row[12], row[9].strip() == "Male", row[5].strip() == "Married-civ-spouse"]
    return x, ">50K" in row[14]


def credit(row):
    numbers = [row[i] for i in (1, 4, 7, 10, 12, 15, 17)]
    return [*numbers, *(row[0] == code for code in ("A11", "A12", "A14")), row[2] == "A34"], row[20] == "1"


def by_and_by(before, after):
    """The world changes little by little in the middle third."""
    rng = random.Random(1)
    pairs = enumerate(zip(before, after))
    return [b if rng.random() < (i - HALF * 2 / 3) / (HALF * 2 / 3) else a for i, (a, b) in pairs]


def clouds(seed):
    x, y = make_classification(HALF, 8, n_informative=5, n_clusters_per_class=3, random_state=seed)
    return list(zip(x.tolist(), y.tolist()))


def moons(seed, turned):
    x, y = make_moons(HALF, noise=0.2, random_state=seed)
    x = x[:, ::-1] if turned else x
    return list(zip(x.tolist(), y.tolist()))


def exam(seed):
    if seed == 0:
        yield "bank", table("bank", f"{MORE}/bank-full.csv", bank, order=lambda _: 0, step=8, delimiter=";")
        yield "taxi", table("taxis", f"{EXAMPLES}/taxis.csv", taxi, order=lambda row: row["pickup"])
        yield "churn", table("churn", f"{MORE}/Churn_Modelling.csv", churn)
        yield "telephone", table("telephone", TELEPHONE, telephone)
        yield "house", table("house", HOUSES, house)
        yield "diamond", table("diamonds", f"{EXAMPLES}/diamonds.csv", diamond)
        yield "income", shuffled("adult-all", income)
        yield "credit", shuffled("german", credit)
        yield "cancer", shuffled(
            "breast-cancer-wisconsin", lambda row: ([value.replace("?", "1") for value in row[:-1]], row[-1] == "4")
        )
        yield "ionosphere", shuffled("ionosphere", lambda row: (row[:-1], row[-1] in ("g", "1")))
    yield "clouds", clouds(seed) + clouds(seed + 100)
    yield "moons", moons(seed, False) + moons(seed + 100, True)
    yield "there and back", [
        row
        for i, which in enumerate((1, 3, 1))
        for row in take(synth.Sine(classification_function=which, seed=seed + 100 * i), 1_000)
    ]
    yield "by and by", by_and_by(
        take(synth.Agrawal(classification_function=2, seed=seed), 2 * HALF),
        take(synth.Agrawal(classification_function=5, seed=seed + 100), 2 * HALF),
    )


def write(path, rows):
    x = np.array([[float(value) for value in row] for row, _ in rows])
    classes = sorted({y for _, y in rows})
    head = []
    for column, (low, high) in enumerate(zip(x.min(axis=0), x.max(axis=0))):
        is_flag = set(np.unique(x[:, column])) <= {0.0, 1.0}
        # Somebody who knows what a number means knows about how big it gets.
        high = high if high > low else low + 1
        head.append(f"x{column}:flag" if is_flag else f"x{column}:{low:.6g}:{high:.6g}")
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
