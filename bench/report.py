"""Turns the results into tables for the documentation and charts for the website.

    python3 bench/report.py

Reads `bench/results/*.csv`. Writes `bench/results/summary.md`, whose parts `docs/source/content.md` inserts, and
`docs/source/charts/*.svg`. Every table of the benchmark counts once, however many splits it had.
"""

import os
import re
import textwrap

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("RESULTS", f"{HERE}/results")
CHARTS = f"{HERE}/../docs/source/charts"
OURS, FIXED = "Nemalite", "Nemalite, 16"
NAMES = {
    "Nemalite": "**Nemalite**", FIXED: "Nemalite, 16 neurons", "network, 16": "Network, 16 neurons",
    "network, 100": "Network, 100 neurons",
}


def read(name):
    return pd.read_csv(f"{RESULTS}/{name}.csv")


def now(name):
    """The same with today's Nemalite, for what doesn't get better by looking at the tables: time, size and keeping its word."""
    before, after = read(name), read(f"after/{name}")
    return pd.concat([after, before[~before.method.isin(after.method.unique())]])


def called(method):
    return NAMES.get(method, method[0].upper() + method[1:])


def per_table(results, value, keys=("table", "method")):
    """Means over the splits, with a column for each method."""
    return results.pivot_table(index=list(keys)[:-1], columns=keys[-1], values=value, aggfunc="mean")


def between(values, seed=0):
    """Where the mean over tables would be with other tables of the same kind, 19 times out of 20."""
    values = np.asarray(values, float)
    draws = np.random.default_rng(seed).integers(0, len(values), (20_000, len(values)))
    return np.quantile(values[draws].mean(axis=1), [0.025, 0.975])


def amount(size):
    if size < 10_000:
        return f"{size / 1000:.1f} KB"
    return f"{size / 1000:.0f} KB" if size < 1e6 else f"{size / 1e6:.1f} MB"


def moment(nanoseconds):
    if nanoseconds < 10:
        return f"{nanoseconds:.1f} ns"
    return f"{nanoseconds:.0f} ns" if nanoseconds < 1000 else f"{nanoseconds / 1000:.1f} µs"


def duration(seconds):
    if seconds >= 0.95:
        return f"{seconds:.1f} s"
    return f"{1000 * seconds:.0f} ms"


def markdown(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def main_table():
    results, native = read("tables"), read("native")
    wrong, loss = per_table(results, "wrong"), per_table(results, "loss")
    ranks = wrong.rank(axis=1).mean()
    seconds = results.groupby("method").seconds.median()
    native = native[native.machine == "any"].groupby("method")[["nanoseconds", "bytes"]].median()
    rows = []
    for method in wrong.mean().sort_values(kind="stable").index:
        gap = (wrong[method] - wrong[OURS]).round(2)
        low, high = between(gap)
        better, worse = (gap > 0).sum(), (gap < 0).sum()
        rows.append([
            called(method), f"{wrong[method].mean():.1f}%", f"{loss[method].mean():.2f}", f"{ranks[method]:.1f}",
            "" if method == OURS else f"{better} : {worse}",
            "" if method == OURS else f"{low:+.1f} to {high:+.1f}",
            moment(native.nanoseconds[method]) if method in native.index else "",
            amount(native.bytes[method]) if method in native.index else "",
            duration(seconds[method]),
        ])
    head = ["", "Wrong", "Loss", "Mean rank", "Nemalite better : worse", "Gap to Nemalite, points", "One answer", "Size", "Learning"]
    return markdown(head, rows)


def families():
    """The third exam in short, with one line for the default settings and the tuned ones. Time and size are from the
    tables of the second one."""
    wrong, native = per_table(third(), "wrong"), now("native")
    seconds = third().groupby("method").seconds.median()
    native = native[native.machine == "any"].groupby("method")[["nanoseconds", "bytes"]].median()
    rows = []
    for method in native.index:
        if method == FIXED:
            continue
        both = [one for one in (method, f"{method}, tuned") if one in wrong]
        rows.append((wrong[both].mean().min(), [
            called(method), f"{wrong[method].mean():.1f}%", f"{wrong[both[1]].mean():.1f}%" if len(both) > 1 else "",
            moment(native.nanoseconds[method]), amount(native.bytes[method]), duration(seconds[method]),
        ]))
    head = ["", "Wrong", "Wrong, tuned", "One answer", "Size", "Learning"]
    return markdown(head, [row for _, row in sorted(rows, key=lambda one: one[0])])


def verdict():
    """What it takes to beat everybody, as written down in `bench/README.md` before anything was measured."""
    results, native, limit, law = read("tables"), read("native"), read("limits"), read("laws")
    wrong = per_table(results, "wrong")
    others = [method for method in wrong if method not in (OURS, FIXED)]
    means = wrong.mean()
    closest = means[others].idxmin()
    gaps = {method: (wrong[method] - wrong[OURS]).round(2) for method in others}
    duels = {method: ((gap > 0).sum(), (gap < 0).sum()) for method, gap in gaps.items()}
    hardest = min(duels, key=lambda method: duels[method][0] - duels[method][1])
    native = native[native.machine == "any"].groupby("method")[["nanoseconds", "bytes"]].median()
    big = native.loc[["random forest", "LightGBM", "XGBoost", "CatBoost"]]
    ours = native.loc[OURS]
    mine = limit[limit.method == OURS]
    broken, refused = 100 * (mine.missed.dropna() > 5).mean(), mine.refused.notna().sum()
    alarms = limit[limit.method.isin([OURS]) | limit.method.str.endswith("same margin")].groupby(["method", "table"]).alarms.mean().groupby("method").mean()
    calmest = alarms.drop(OURS).idxmin()
    kept = law[(law.method == "Nemalite, with the law") & law.law.notna()]
    claims = [
        ("Fewer wrong answers than everybody, on average", means[OURS] < means[others].min(),
         f"{means[OURS]:.1f}%, and {means[closest]:.1f}% for {called(closest)}, the next best"),
        ("Better than each of them on more tables than worse", all(better > worse for better, worse in duels.values()),
         f"closest with {called(hardest)}: better on {duels[hardest][0]}, worse on {duels[hardest][1]}"),
        ("Faster and smaller than every forest and all boosting", ours.nanoseconds < big.nanoseconds.min() and ours.bytes < big.bytes.min(),
         f"{moment(ours.nanoseconds)} and {amount(ours.bytes)}, and {moment(big.nanoseconds.min())} and {amount(big.bytes.min())} at best"),
        ("Keeps the limit, never refuses, fewest false alarms", broken <= 5 and refused == 0 and alarms[OURS] < alarms.drop(OURS).min(),
         f"broken in {broken:.0f}% of runs, refused {refused} times, {alarms[OURS]:.1f}% false alarms, and {alarms[calmest]:.1f}% for {called(calmest).split(',')[0]}"),
        ("Keeps every law and never refuses", (kept.broken.dropna() == 0).all() and kept.refused.isna().all(),
         f"{(kept.broken == 0).sum()} of {len(kept)}"),
    ]
    rows = [[what, "yes" if holds else "**no**", how] for what, holds, how in claims]
    return markdown(["What it takes", "Came true", "What came out"], rows)


def every_table():
    wrong, about = per_table(read("tables"), "wrong"), read("about").set_index("table")
    methods = [OURS, FIXED, "logistic regression", "decision tree, tuned", "random forest, tuned",
               "LightGBM, tuned", "XGBoost, tuned", "CatBoost", "network, 100"]
    rows = []
    for table, line in wrong.iterrows():
        best = line[methods].round(1).min()
        cells = [f"**{line[method]:.1f}**" if round(line[method], 1) == best else f"{line[method]:.1f}" for method in methods]
        facts = about.loc[table]
        rows.append([f"`{table}`", int(facts.inputs), int(facts.classes), f"{100 - facts.most_common:.1f}", *cells])
    return markdown(["Table", "Inputs", "Classes", "Always the most common", *(called(m).strip("*") for m in methods)], rows)


def growing(name):
    wrong = read(name).pivot_table(index=["table", "labels"], columns="method", values="wrong").groupby("labels").mean()
    order = wrong.iloc[-1].sort_values().index
    rows = [[called(method), *(f"{value:.1f}%" for value in wrong[method])] for method in order]
    return markdown(["", *(f"{count:,} rows" for count in wrong.index)], rows)


def limits(read=read):
    results = read("limits")
    results["broken"] = np.where(results.missed.isna(), np.nan, results.missed > 5)
    # Only where everybody has an answer, or somebody who refuses the hard ones would look better.
    everywhere = results[~results.table.isin(results[results.refused.notna()].table)]
    rows = []
    # The website has no room for the way that only keeps a limit on average.
    shown = [method for method in dict.fromkeys(results.method) if read is not now or method != "Nemalite, on average"]
    for method in shown:
        mine, all = everywhere[everywhere.method == method], results[results.method == method]
        means = mine.groupby("table")[["broken", "missed", "alarms"]].mean().mean()
        rows.append([
            called(method), f"{100 * means.broken:.0f}%", f"{means.missed:.1f}%", f"{means.alarms:.1f}%",
            f"{all[all.refused.notna()].table.nunique()} of {all.table.nunique()}",
        ])
    return markdown(["", "Broken on new rows", "Missed", "False alarms", "Tables where it refuses"], rows)


def laws(read=read):
    results = read("laws")
    results = results[results.law.notna()]
    results["breaks"] = np.where(results.broken.isna(), np.nan, results.broken > 0)
    rows = []
    means = results.groupby(["method", "table"])[["breaks", "broken"]].mean().groupby("method").mean()
    counts = results.groupby("method")
    for method in means.sort_values(["breaks", "broken"], kind="stable").index:
        line = means.loc[method]
        rows.append([
            called(method), f"{100 * line.breaks:.0f}%", f"{line.broken:.1f}%",
            f"{counts.get_group(method).refused.notna().sum()} of {len(counts.get_group(method))}",
        ])
    return markdown(["", "Models that break it", "Inputs for which they do", "Refused"], rows)


def third():
    """Everybody in the third exam, TabPFN included."""
    return pd.concat([read("third/third"), read("third/tabpfn").assign(method="TabPFN")])


def rivals_of_third():
    """For each of them, the share of wrong answers, and the gap to Nemalite on every table."""
    wrong = per_table(third(), "wrong")
    assert wrong.notna().all().all()
    others = [method for method in wrong.mean().sort_values(kind="stable").index if method not in (OURS, FIXED)]
    return wrong, {method: (wrong[method] - wrong[OURS]).round(2) for method in others}


def third_table():
    wrong, gaps = rivals_of_third()
    loss = per_table(third(), "loss").mean()
    seconds = third().groupby("method").seconds.median()
    rows = []
    for method in wrong.mean().sort_values(kind="stable").index:
        line = [called(method), f"{wrong[method].mean():.1f}%", f"{loss[method]:.2f}"]
        if method in gaps:
            low, high = between(gaps[method])
            line += [f"{gaps[method].mean():.2f}", f"{low:+.2f} to {high:+.2f}", f"{(gaps[method] > 0).sum()} : {(gaps[method] < 0).sum()}"]
        else:
            line += [""] * 3
        rows.append([*line, duration(seconds[method]) + (", with all answers" if method == "TabPFN" else "")])
    head = ["", "Wrong", "Loss", "Behind Nemalite, points", "19 times out of 20", "Nemalite better : worse", "Learning"]
    return markdown(head, rows)


def third_verdict():
    """What it takes to beat everybody at once, as written down in `bench/README.md` before anybody had seen a table."""
    wrong, gaps = rivals_of_third()
    lows = {method: between(gap)[0] for method, gap in gaps.items()}
    duels = {method: ((gap > 0).sum(), (gap < 0).sum()) for method, gap in gaps.items()}
    closest = min(lows, key=lows.get)
    hardest = min(duels, key=lambda method: duels[method][0] - duels[method][1])
    low, high = between(gaps[closest])
    claims = [
        ("Fewer wrong answers than each of the 14 others, by so much that it isn't luck", all(low > 0 for low in lows.values()),
         f"{wrong[OURS].mean():.1f}%. Closest is {called(closest)} with {wrong[closest].mean():.1f}%, and the gap is {low:.2f} to {high:.2f} points"),
        ("Better than each of them on more tables than worse", all(better > worse for better, worse in duels.values()),
         f"closest with {called(hardest)}: better on {duels[hardest][0]}, worse on {duels[hardest][1]}"),
    ]
    rows = [[what, "yes" if holds else "**no**", how] for what, holds, how in claims]
    return markdown(["What it takes", "Came true", "What came out"], rows)


def pretrained():
    """TabPFN, with at most 700 rows to learn from for everybody. The rules are in `bench/README.md`."""
    theirs = read("tabpfn").assign(method="TabPFN")
    few, many = read("tables"), read("labels")
    # Tables with fewer than 1,000 rows have at most 700 to learn from anyway.
    small = few[few.table.isin(theirs.table) & ~few.table.isin(many.table) & few.method.isin(many.method.unique())]
    large = many[(many.labels == 700) & many.table.isin(theirs.table)]
    results = pd.concat([small, large, theirs])
    wrong, loss = per_table(results, "wrong"), per_table(results, "loss")
    assert wrong.notna().all().all()
    small = wrong.index.isin(small.table)
    seconds = results.groupby("method").seconds.median()
    rows = []
    for method in wrong.mean().sort_values(kind="stable").index:
        gap = (wrong[method] - wrong[OURS]).round(2)
        low, high = between(gap)
        rows.append([
            called(method), f"{wrong[method].mean():.1f}%", f"{wrong[method][small].mean():.1f}%", f"{wrong[method][~small].mean():.1f}%",
            f"{loss[method].mean():.2f}",
            "" if method == OURS else f"{(gap > 0).sum()} : {(gap < 0).sum()}",
            "" if method == OURS else f"{low:+.1f} to {high:+.1f}",
            duration(seconds[method]) + (", with all answers" if method == "TabPFN" else ""),
        ])
    head = ["", "Wrong", f"{small.sum()} small tables", f"{(~small).sum()} larger ones", "Loss", "Nemalite better : worse",
            "Gap to Nemalite, points", "Learning"]
    return markdown(head, rows)


def streams():
    path = f"{RESULTS}/streams.csv"
    return "" if not os.path.exists(path) else open(path, encoding="utf-8").read()


# Charts. Their colors and typefaces are in `docs/source/template.html`, under `.ch`.


def svg(name, width, height, label, parts):
    os.makedirs(CHARTS, exist_ok=True)
    text = f'<svg class="ch" viewBox="0 0 {width} {height}" role="img" aria-label="{label}">{"".join(parts)}</svg>\n'
    open(f"{CHARTS}/{name}.svg", "w", encoding="utf-8").write(text)


def words(x, y, text, kind="", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{kind}" text-anchor="{anchor}">{text}</text>'


def line(x1, y1, x2, y2, kind="g"):
    return f'<path class="{kind}" d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}"/>'


# Where names go that would cover each other or the circles.
APART = {
    "LightGBM": (4, -50), "XGBoost": (4, -28), "random forest": (24, 40), "CatBoost": (-6, -40), "decision tree": (6, -26),
}


def chart_map():
    """Time for an answer, wrong answers and size, all at once."""
    wrong, native = per_table(third(), "wrong").mean(), now("native")
    native = native[native.machine == "any"].groupby("method")[["nanoseconds", "bytes"]].median()
    methods = [method for method in native.index if method != FIXED]
    width, height, left, right, top, bottom = 480, 400, 44, 16, 22, 48
    low, high = 1, 10 ** np.ceil(np.log10(native.nanoseconds.max()))
    floor, ceiling = np.floor(wrong[methods].min() / 2) * 2 - 1.5, np.ceil(wrong[methods].max() / 2) * 2 + 1
    x = lambda ns: left + (np.log10(max(ns, low)) - np.log10(low)) / np.log10(high / low) * (width - left - right)
    y = lambda share: top + (share - floor) / (ceiling - floor) * (height - top - bottom)
    parts = []
    for power in range(int(np.log10(high)) + 1):
        parts += [line(x(10**power), top, x(10**power), height - bottom)]
        parts += [words(x(10**power), height - bottom + 18, ["1 ns", "10", "100", "1 µs", "10", "100", "1 ms"][power], "q", "middle")]
    for share in range(int(np.ceil(floor / 2) * 2), int(ceiling) + 1, 2):
        parts += [line(left, y(share), width - right, y(share)), words(left - 8, y(share) + 4, f"{share}%", "q", "end")]
    parts.append(words((left + width - right) / 2, height - 8, "time for one answer, in a finished program", "q", "middle"))
    parts.append(words(left + 6, top + 14, "↑ fewer wrong answers", "q"))
    for method in sorted(methods, key=lambda one: -native.bytes[one]):
        radius = 2.2 * (native.bytes[method] / 100) ** 0.28
        cx, cy = x(native.nanoseconds[method]), y(wrong[method])
        kind = "n" if method == OURS else "d"
        title = f"{method}: {wrong[method]:.1f}% wrong, {moment(native.nanoseconds[method])}, {amount(native.bytes[method])}"
        parts.append(f'<circle class="{kind}" cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}"><title>{title}</title></circle>')
        name = called(method).strip("*").replace(" neurons", "")
        if method in APART:
            dx, dy = APART[method]
            parts.append(line(cx, cy, cx + dx, cy + dy + (4 if dy < 0 else -11), "o") + words(cx + dx, cy + dy, name, "", "middle"))
        else:
            is_left = method in ("network, 100", OURS)
            parts.append(words(cx - radius - 5 if is_left else cx + radius + 5, cy + 4, name, "", "end" if is_left else "start"))
    svg("map", width, height, "Time for one answer and share of wrong answers. " + "; ".join(
        f"{method}: {wrong[method]:.1f}% wrong, {moment(native.nanoseconds[method])}, {amount(native.bytes[method])}" for method in methods), parts)


def chart_gaps():
    """How far everybody is behind Nemalite in the third exam, and how sure that is."""
    _, gaps = rivals_of_third()
    left, width, top, step = 172, 480, 40, 25
    height = top + step * len(gaps) + 30
    most = max(between(gap)[1] for gap in gaps.values())
    least = min(0, *(between(gap)[0] for gap in gaps.values()))
    x = lambda points: left + (points - least) / (most - least) * (width - left - 14)
    parts = []
    for points in range(int(np.floor(least)), int(most) + 1):
        if points >= least:
            parts.append(line(x(points), top - 12, x(points), height - 34))
            parts.append(words(x(points), top - 18, "Nemalite" if points == 0 else f"+{points}", "" if points == 0 else "q", "middle"))
    parts.append(f'<path class="m" d="M{x(0):.1f} {top - 12}V{height - 34}"/>')
    for k, (method, gap) in enumerate(gaps.items()):
        y, (low, high) = top + step * k + 4, between(gap)
        title = f"{method}: {gap.mean():.2f} points behind, {low:.2f} to {high:.2f}"
        parts.append(words(left - 14, y + 4, called(method), "", "end"))
        parts.append(f'<path class="i" d="M{x(low):.1f} {y}H{x(high):.1f}"><title>{title}</title></path>')
        parts.append(f'<circle class="d" cx="{x(gap.mean()):.1f}" cy="{y}" r="4.6"><title>{title}</title></circle>')
    parts.append(words((left + width) / 2, height - 8, "more wrong answers in 100", "q", "middle"))
    svg("gaps", width, height, "How many percentage points more wrong answers everybody has than Nemalite. " + "; ".join(
        f"{method}: {gap.mean():.2f}" for method, gap in gaps.items()), parts)


def chart_strips():
    """One line per table: how many points everybody is behind the best one."""
    wrong = per_table(read("tables"), "wrong").drop(columns=FIXED)
    behind = wrong.sub(wrong.min(axis=1), axis=0)
    behind = behind.sort_values(OURS, kind="stable")
    most, step, left, width, top = 20, 17, 158, 480, 24
    height = top + step * len(behind) + 34
    x = lambda points: left + min(points, most) / most * (width - left - 16)
    parts = []
    for points in range(0, most + 1, 5):
        parts.append(line(x(points), top - 6, x(points), height - 30))
        parts.append(words(x(points), top - 12, "best" if points == 0 else f"+{points}", "q", "middle"))
    for k, (table, row) in enumerate(behind.iterrows()):
        y = top + step * k + 8
        # Without the number that some have in front, and what everybody can do without.
        short = re.sub(r"^\d+_|_wisconsin|analcatdata_|_records|_symboling|_type|_cleveland", "", table)
        parts.append(words(left - 12, y + 4, short.replace("_", " "), "", "end"))
        for method, points in row.items():
            if method != OURS:
                parts.append(f'<circle class="d" cx="{x(points):.1f}" cy="{y}" r="3.4"><title>{table}, {method}: {wrong[method][table]:.1f}% wrong</title></circle>')
        parts.append(f'<circle class="n" cx="{x(row[OURS]):.1f}" cy="{y}" r="5.6"><title>{table}, Nemalite: {wrong[OURS][table]:.1f}% wrong</title></circle>')
    parts.append(words((left + width) / 2, height - 8, "percentage points behind the best one", "q", "middle"))
    svg("strips", width, height, "How far everybody is behind the best method on each table", parts)


def chart_rows():
    """Wrong answers by number of rows to learn from, in two parts."""
    parts, width, top = [], 480, 0
    for name, title in (("labels", "at least 1,000 rows"), ("rows", "at least 14,000 rows")):
        found = read(name)
        wrong = found.pivot_table(index=["table", "labels"], columns="method", values="wrong").groupby("labels").mean()
        tables = found.table.nunique()
        left, right, height = 40, 132, 210
        step = 5 if wrong.max().max() - wrong.min().min() > 10 else 2
        low, high = np.floor(wrong.min().min() / step) * step, np.ceil(wrong.max().max() / step) * step
        counts = np.log(wrong.index.to_numpy(float))
        x = lambda count: left + (np.log(count) - counts[0]) / (counts[-1] - counts[0]) * (width - left - right)
        y = lambda share: top + 34 + (high - share) / (high - low) * (height - 70)
        parts.append(words(left, top + 16, f"the {tables} tables with {title}"))
        for share in np.arange(low, high + 1, step):
            parts += [line(left, y(share), width - right, y(share)), words(left - 7, y(share) + 4, f"{share:.0f}%", "q", "end")]
        for count in wrong.index:
            parts.append(words(x(count), top + height - 14, f"{count:,}", "q", "middle"))
        for method in wrong:
            path = "L".join(f"{x(count):.1f} {y(value):.1f}" for count, value in wrong[method].items())
            parts.append(f'<path class="{"m" if method == OURS else "l"}" d="M{path}"><title>{method}</title></path>')
        last = wrong.iloc[-1].sort_values(ascending=False)
        for method, at in zip(last.index, spread([y(value) for value in last])):
            parts.append(words(width - right + 8, at + 4, called(method).strip("*"), "" if method == OURS else "q"))
        top += height + 14
    svg("rows", width, top, "Wrong answers by number of rows to learn from", parts)


def in_short():
    """What the text says about everybody at once, so that nobody has to look it up."""
    wrong, _ = rivals_of_third()
    others = wrong.drop(columns=[OURS, FIXED])
    ahead = (wrong[OURS].round(2) <= others.min(axis=1).round(2)).sum()
    near = (wrong[OURS] - others.min(axis=1) <= 1).sum()
    small = wrong.index.isin(third().groupby("table").split.nunique().pipe(lambda n: n[n == 3]).index)
    means = {name: wrong[part].mean() for name, part in (("small", small), ("large", ~small))}
    lines = [f"- {len(wrong)} tables. On {ahead} of them nobody was better than Nemalite, and on {near} it was at most a point behind the best one."]
    for name, mean in means.items():
        best = mean.drop([OURS, FIXED]).idxmin()
        lines.append(f"- {name}, {small.sum() if name == 'small' else (~small).sum()} tables: {mean[OURS]:.1f}%, and {mean[best]:.1f}% for {called(best)}, the next best.")
    gaps = (others.sub(wrong[OURS], axis=0)).mean(axis=1).sort_values()
    lines += [f"- `{table}`: {wrong[OURS][table]:.1f}%, and {others.loc[table].min():.1f}% for {called(others.loc[table].idxmin())}." for table in gaps.index[:6]]
    return "\n".join(lines)


def spread(places, gap=15):
    """Moves labels apart that come from top to bottom, no further than they have to."""
    found = list(places)
    for i in range(1, len(found)):
        found[i] = max(found[i], found[i - 1] + gap)
    found[-1] = min(found[-1], places[-1] + gap / 2)
    for i in reversed(range(len(found) - 1)):
        found[i] = min(found[i], found[i + 1] - gap)
    return found


PARTS = {
    "third": third_table, "third-verdict": third_verdict,
    "verdict": verdict, "families": families, "tables": main_table, "every": every_table, "labels": lambda: growing("labels"), "rows": lambda: growing("rows"),
    "limits": limits, "laws": laws, "pretrained": pretrained, "limits-now": lambda: limits(now), "laws-now": lambda: laws(now),
    "in-short": in_short,
}


def main():
    out = ["<!-- Written by bench/report.py from the files next to it. -->"]
    for name, part in PARTS.items():
        out.append(f"<!-- part: {name} -->\n{part()}")
    open(f"{RESULTS}/summary.md", "w", encoding="utf-8").write("\n\n".join(out) + "\n<!-- part: end -->\n")
    chart_gaps()
    chart_map()
    chart_strips()
    chart_rows()


if __name__ == "__main__":
    main()
