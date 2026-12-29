"""How big the others are after a stream, and how long they take for one answer.

    python3 size.py <stream.csv>
"""

import pickle
import sys
import time

import numpy as np
from others import BATCH, ONLINE


def main(path):
    rows = np.loadtxt(path, delimiter=",", skiprows=1)
    x, y = rows[:, :-1], rows[:, -1].astype(int)
    print("method,bytes,microseconds")
    for name, make in {**BATCH, **ONLINE}.items():
        model = make()
        if name in BATCH:
            model.fit(x[-500:], y[-500:])
            questions, ask = [row[None] for row in x[-200:]], model.predict
        else:
            for row, right in zip(x.tolist(), y.tolist()):
                model.learn_one(dict(enumerate(row)), right)
            questions, ask = [dict(enumerate(row)) for row in x[-200:].tolist()], model.predict_one
        times = []
        for question in questions:
            started = time.perf_counter()
            ask(question)
            times.append(time.perf_counter() - started)
        print(f'"{name}",{len(pickle.dumps(model))},{1e6 * np.median(times):.0f}')


if __name__ == "__main__":
    main(sys.argv[1])
