# Benchmark

Compares Nemalite with other ways to learn a decision, on streams in which each row has to be answered before
the right answer comes in. The results and the rules are on the page
[Compared with others](https://kamilrybacki.github.io/nemalite/#compared).

```sh
pip install river scikit-learn lightgbm
python3 bench/streams.py streams exam
python3 bench/others.py streams 3 > others.csv

cargo build --release -p bench
./target/release/bench streams/sine.0.csv > answers.txt
```

`bench` prints one answer per row. The right ones are in the last column of the stream. `EVENTS=1` also prints
what it did in the background, and `HIDDEN=auto` lets the network find its own size.

`size.py` measures how big the others are and how long they take for one answer.

**The streams in `exam` are for measuring, never for improving.** Whoever changes how Nemalite learns uses those
in `tune`, and measures the others once at the end. If somebody has looked at them while changing something, they
are worth nothing any more, and new ones are needed.

Measuring again is fine, as long as nothing is changed because of what comes out.

They had to be replaced twice in December 2026. The first two exams are part of `tune` now.
