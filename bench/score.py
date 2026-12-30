"""Lets Nemalite decide about all streams, and compares its answers with the right ones.

    python3 score.py <folder> <runs>

Prints the share of wrong answers for each stream, like `others.py`.
"""

import glob
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../target/release/bench")


def main(folder, runs):
    wrong = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(f"{folder}/*.csv")):
        stream, run, _ = os.path.basename(path).rsplit(".", 2)
        if int(run) >= runs:
            continue
        right = [line.rsplit(",", 1)[1] for line in open(path, encoding="utf-8").read().splitlines()[1:]]
        for name, hidden in (("Nemalite", "16"), ("Nemalite, auto", "auto")):
            done = subprocess.run([BENCH, path], capture_output=True, text=True, env=os.environ | {"HIDDEN": hidden})
            said = done.stdout.split()
            if done.returncode or len(said) != len(right):
                raise RuntimeError(f"{path}: {len(said)} answers to {len(right)} rows\n{done.stderr[-500:]}")
            wrong[name][stream].append(100 * np.mean([one != other for one, other in zip(said, right)]))
    streams = list(next(iter(wrong.values())))
    print("method," + ",".join(streams) + ",mean")
    for name, results in wrong.items():
        means = [np.mean(results[stream]) for stream in streams]
        print(f'"{name}",' + ",".join(f"{value:.2f}" for value in [*means, np.mean(means)]))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
