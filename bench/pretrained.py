"""Measures the first TabPFN, a large network that has learned from millions of made-up tables how to read a new one.

    python3 pretrained.py <folder of tables.py> <folder for results> second|third [<processes>]
    python3 pretrained.py <folder of tables.py> one <table>    # how long an answer takes

It isn't in `rivals.py` because it needs PyTorch, 100 MB of weights and about a minute for every table. The rules are in
`README.md`. What is there already isn't measured again.
"""

import csv
import functools
import glob
import multiprocessing
import os
import sys
import time
import typing
import warnings

import numpy as np
import torch
import torch.nn.modules.transformer
from run import THIRD, Table, grade, splits_of_third
from tables import ASK, FIRST, SPLITS, SPLITS_OF_SMALL, split

warnings.filterwarnings("ignore")

# It was made for up to 1,000 rows and refuses more than 100 columns. In the second exam, everybody was asked at 700
# rows anyway. The third one has as many as it was made for.
COLUMNS = 100
# As in its paper. The default is 3, which is faster and less exact.
VOICES = 32
# Rows that are asked about at once. The answers are the same with any number.
PORTION = 2_500
HEAD = ["table", "split", "labels", "wrong", "loss", "area", "seconds"]


@functools.cache
def load():
    """Two names have changed in PyTorch and scikit-learn since it came out. Nothing else about it is touched."""
    torch.nn.modules.transformer.Optional = typing.Optional
    from tabpfn.scripts import transformer_prediction_interface as its

    def renamed(check):
        @functools.wraps(check)
        def call(*values, force_all_finite=True, **more):
            return check(*values, ensure_all_finite=force_all_finite, **more)

        return call

    its.check_X_y, its.check_array = renamed(its.check_X_y), renamed(its.check_array)
    return its.TabPFNClassifier


def rows_of(table, seed, exam):
    if exam == "third":
        return split(len(table.y), seed, *THIRD)
    learn, asks = split(len(table.y), seed, ask=ASK)
    return learn[:700], asks


def learned(folder, name, seed, exam):
    torch.set_num_threads(1)
    table = Table(folder, name)
    learn, asks = rows_of(table, seed, exam)
    model = load()(device="cpu", N_ensemble_configurations=VOICES, batch_size_inference=4, seed=0)
    return table, learn, asks, model.fit(table.x[learn], table.y[learn])


def one(folder, name):
    table, _, asks, model = learned(folder, name, 0, "second")
    # The first one also reads the weights.
    model.predict_proba(table.x[asks[:1]])
    for count in (1, 400):
        began = time.perf_counter()
        model.predict_proba(table.x[asks[:count]])
        print(f"{count} at once: {(time.perf_counter() - began) / count:.3f} s for each")


def work(job):
    folder, name, seed, exam = job
    began = time.process_time()
    table, learn, asks, model = learned(folder, name, seed, exam)
    parts = [model.predict_proba(table.x[asks[at : at + PORTION]]) for at in range(0, len(asks), PORTION)]
    seconds = time.process_time() - began
    chances = np.zeros((len(asks), table.classes))
    # A class that none of the rows has gets no column from it.
    chances[:, model.classes_.astype(int)] = np.concatenate(parts)
    return [name, seed, len(learn), *grade(chances, table.y[asks]), f"{seconds:.1f}"]


def main(folder, out, exam, processes=2):
    path = f"{out}/tabpfn.csv"
    known = list(csv.reader(open(path, encoding="utf-8")))[1:] if os.path.exists(path) else []
    if not known:
        open(path, "w", encoding="utf-8").write(",".join(HEAD) + "\n")
    done = {(row[0], int(row[1])) for row in known}
    jobs = []
    for file in sorted(glob.glob(f"{folder}/*.npz")):
        name = os.path.basename(file)[:-4]
        table = Table(folder, name)
        if table.x.shape[1] <= COLUMNS:
            second = SPLITS if len(table.y) >= FIRST else SPLITS_OF_SMALL
            splits = splits_of_third(len(table.y)) if exam == "third" else second
            jobs += [(folder, name, seed, exam) for seed in range(splits)]
    # The first split of every table comes first, so that all tables count even if somebody stops it.
    jobs = sorted((job for job in jobs if job[1:3] not in done), key=lambda job: job[2])
    with multiprocessing.Pool(int(processes)) as pool, open(path, "a", encoding="utf-8", newline="") as file:
        for row in pool.imap_unordered(work, jobs):
            csv.writer(file, lineterminator="\n").writerow(row)
            file.flush()
            print(*row, flush=True)


if __name__ == "__main__":
    one(sys.argv[1], sys.argv[3]) if sys.argv[2] == "one" else main(*sys.argv[1:])
