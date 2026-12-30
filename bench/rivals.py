"""Everybody who takes part, as functions from rows to learn from to a model that knows probabilities."""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import subprocess
import tempfile
import time
import warnings

import catboost
import lightgbm
import numpy as np
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../target/release/table")
# Settings that are tried for everybody with "tuned" in the name, on a quarter of the rows that is held out.
TRIES = 20

DEFAULT = {
    "logistic regression": lambda **more: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **more)),
    "decision tree": lambda **more: DecisionTreeClassifier(random_state=0, **more),
    "random forest": lambda **more: RandomForestClassifier(random_state=0, **more),
    "LightGBM": lambda **more: lightgbm.LGBMClassifier(random_state=0, verbose=-1, n_jobs=1, **more),
    "XGBoost": lambda **more: xgboost.XGBClassifier(random_state=0, n_jobs=1, **more),
    "CatBoost": lambda **more: catboost.CatBoostClassifier(random_seed=0, thread_count=1, logging_level="Silent",
                                                           allow_writing_files=False, **more),
    "network, 16": lambda **more: make_pipeline(StandardScaler(), MLPClassifier((16,), max_iter=300, random_state=0)),
    "network, 100": lambda **more: make_pipeline(StandardScaler(), MLPClassifier((100,), max_iter=300, random_state=0)),
}


def between(rng, low, high):
    """Evenly on a logarithmic scale."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


SPACE = {
    "logistic regression": lambda rng: {"C": between(rng, 1e-3, 1e3)},
    "decision tree": lambda rng: {
        "max_depth": int(rng.integers(2, 21)), "min_samples_leaf": int(between(rng, 1, 60)),
        "criterion": str(rng.choice(["gini", "entropy"])),
    },
    "random forest": lambda rng: {
        "n_estimators": 200, "max_features": rng.uniform(0.1, 1.0), "min_samples_leaf": int(between(rng, 1, 20)),
    },
    "LightGBM": lambda rng: {
        "n_estimators": int(between(rng, 30, 600)), "learning_rate": between(rng, 0.01, 0.3),
        "num_leaves": int(between(rng, 4, 128)), "min_child_samples": int(between(rng, 3, 100)),
        "subsample": rng.uniform(0.5, 1), "subsample_freq": 1, "colsample_bytree": rng.uniform(0.4, 1),
        "reg_lambda": between(rng, 1e-3, 10),
    },
    "XGBoost": lambda rng: {
        "n_estimators": int(between(rng, 30, 600)), "learning_rate": between(rng, 0.01, 0.3),
        "max_depth": int(rng.integers(2, 11)), "min_child_weight": between(rng, 0.1, 20),
        "subsample": rng.uniform(0.5, 1), "colsample_bytree": rng.uniform(0.4, 1), "reg_lambda": between(rng, 1e-3, 10),
    },
}


def known(y, classes):
    """The classes that are in these rows, and each of them as a number without gaps."""
    found = np.unique(y)
    return found, np.searchsorted(found, y)


class Fitted:
    def __init__(self, make, x, y, classes):
        self.classes, self.found = classes, np.unique(y)
        self.model = make().fit(x, np.searchsorted(self.found, y)) if len(self.found) > 1 else None

    def chances(self, x):
        all = np.zeros((len(x), self.classes))
        all[:, self.found] = 1.0 if self.model is None else self.model.predict_proba(x)
        return all


def tuned(name, x, y, classes):
    rng = np.random.default_rng(0)
    order = rng.permutation(len(y))
    held, rest = order[: len(y) // 4], order[len(y) // 4 :]
    best = (np.inf, None)
    # The defaults are the first try, so that nobody gets worse by bad luck alone.
    for settings in [{}, *(SPACE[name](rng) for _ in range(TRIES - 1))]:
        model = Fitted(lambda: DEFAULT[name](**settings), x[rest], y[rest], classes)
        loss = loss_of(model.chances(x[held]), y[held])
        best = min(best, (loss, settings), key=lambda one: one[0])
    return Fitted(lambda: DEFAULT[name](**best[1]), x, y, classes)


def loss_of(chances, y):
    chances = np.clip(chances, 1e-6, 1)
    return float(-np.log(chances[np.arange(len(y)), y] / chances.sum(axis=1)).mean())


def rival(name, x, y, classes, ask):
    """Probabilities for the rows in `ask`, and how many seconds it took to learn."""
    start = time.perf_counter()
    if name.endswith(", tuned"):
        model = tuned(name.removesuffix(", tuned"), x, y, classes)
    else:
        model = Fitted(DEFAULT[name], x, y, classes)
    seconds = time.perf_counter() - start
    return model.chances(ask), seconds


NEMALITE = {"Nemalite": {"SOURCE": "metric", "HIDDEN": "auto"}, "Nemalite, 16": {"SOURCE": "metric", "HIDDEN": "16"}}


def nemalite(learn, asks, **settings):
    """The same for paths of tables, and how big it got. `None` if it refuses."""
    environment = {key: value for key, value in os.environ.items() if key.isupper()} | settings
    done = subprocess.run([TABLE, learn, *asks], capture_output=True, text=True, env=environment)
    if done.returncode:
        return None, done.stderr.strip()
    chances = np.array([[float(one) for one in line.split(",")] for line in done.stdout.splitlines()])
    seconds, size, shape, goals = done.stderr.strip().split(",", 3)
    return chances, {"seconds": float(seconds), "bytes": int(size), "shape": shape, "goals": goals}


METHODS = [*NEMALITE, *DEFAULT, *(f"{name}, tuned" for name in SPACE)]
