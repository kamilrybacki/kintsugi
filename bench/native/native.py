"""How long everybody takes for one answer and how big they are, as part of a finished program.

    python3 native/native.py <folder of tables.py> <results.csv> [<folder to work in>]

Models of the others become C, see `export.py`, and gcc compiles them. For trees there are two ways to write them
down, and the better number of both counts, for time and for size separately. Nemalite is a crate with real
`#[nematic_fn]`s. Everybody gets the same 5,000 rows, one at a time, in random order. The fastest of 20 passes
counts. At least 99 of 100 answers have to be those of the original, because the C code adds 32-bit numbers.
"""

import csv
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from export import EXPORT
from rivals import DEFAULT, Fitted
from run import Table
from tables import split, write

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PASSES = 20
MACHINES = {"any": [], "avx2": ["-march=x86-64-v3"]}


def run(*words, **more):
    done = subprocess.run(list(map(str, words)), capture_output=True, text=True, **more)
    if done.returncode:
        raise RuntimeError(f"{' '.join(map(str, words[:6]))}\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}")
    return done.stdout


def size(path):
    """Code and numbers in an object file."""
    parts = re.findall(r"^\.(text|rodata|data)\S*\s+(\d+)", run("size", "-A", path), re.M)
    return sum(int(count) for _, count in parts)


def competitor(name, fitted, classes, rows, expected, work, writer, table):
    sources = EXPORT[name](fitted.model, classes)
    for machine, flags in MACHINES.items():
        times, sizes = [], []
        for way, code in sources.items():
            open(f"{work}/model.c", "w", encoding="utf-8").write(code)
            level = "-O2" if way == "branches" else "-O3"
            run("gcc", level, *flags, "-c", f"{work}/model.c", "-o", f"{work}/model.o")
            run("gcc", "-O2", f"{HERE}/time.c", f"{work}/model.o", "-o", f"{work}/model")
            first, *answers = run(f"{work}/model", rows, *shape_of(rows), PASSES).split()
            same = np.mean(np.array(answers, int) == expected)
            if same < 0.99:
                raise RuntimeError(f"{table}, {name}, {way}: only {same:.2%} of the answers are the same")
            times.append(float(first))
            sizes.append(size(f"{work}/model.o"))
        writer.writerow([table, name, machine, f"{min(times):.2f}", min(sizes)])


SHAPES = {}


def shape_of(path):
    return SHAPES[path]


def rust(tables, work):
    """A crate with one function per table."""
    code = [open(f"{HERE}/main.rs", encoding="utf-8").read()]
    calls = []
    for k, (table, learn, _) in enumerate(tables):
        x = table.x[learn].astype(np.float32)
        fields, reads = [], []
        for i, flag in enumerate(table.is_flag):
            low, high = float(x[:, i].min()), float(x[:, i].max())
            high = high if high > low else low + 1
            fields.append(f"x{i}: bool," if flag else f"#[range({low!r}..={high!r})] x{i}: f32,")
            reads.append(f"x{i}: v[{i}]{' > 0.5' if flag else ''},")
        options = "".join(f"A{i}," for i in range(table.classes))
        answer = "bool" if table.classes == 2 else "Answer"
        first = "false" if table.classes == 2 else "Answer::A0"
        kind = "" if table.classes == 2 else f"#[derive(Clone, Copy, Debug, PartialEq, Features)] pub enum Answer {{ {options} }}"
        code.append(f"""
mod t{k} {{
    use nemalite::{{EvalCase, Features, nematic_fn}};
    #[derive(Clone, Copy, Debug, Features)] pub struct Row {{ {' '.join(fields)} }}
    {kind}
    pub fn read(v: &[f32]) -> Row {{ Row {{ {' '.join(reads)} }} }}
    fn cases() -> Vec<EvalCase<Row, {answer}>> {{ let row = read(&[0.0; {len(fields)}]); vec![EvalCase::new(row, {first}), EvalCase::new(row, {first})] }}
    #[nematic_fn(behavior = "{table.name}", eval_suite = [cases])]
    pub fn decide(row: Row) -> {answer};
    #[inline(never)] #[unsafe(no_mangle)] pub extern "Rust" fn ask_{k}(row: &Row) -> i32 {{ decide(*row) as i32 }}
    #[nematic_fn(behavior = "{table.name}", eval_suite = [cases], hidden = auto)]
    pub fn decide_auto(row: Row) -> {answer};
    #[inline(never)] #[unsafe(no_mangle)] pub extern "Rust" fn ask_auto_{k}(row: &Row) -> i32 {{ decide_auto(*row) as i32 }}
}}""")
        calls.append(f'"{table.name}" => work!(t{k}, decide, ask_{k}, folder, name, "{table.name}"),')
        calls.append(f'"{table.name}+auto" => work!(t{k}, decide_auto, ask_auto_{k}, folder, name, "{table.name}"),')
    code.append("fn one(folder: &str, name: &str) { match name { " + " ".join(calls) + ' _ => panic!("{name}") } }')
    os.makedirs(f"{work}/crate/src", exist_ok=True)
    open(f"{work}/crate/src/main.rs", "w", encoding="utf-8").write("\n".join(code))
    manifest = open(f"{HERE}/Cargo.toml.txt", encoding="utf-8").read().replace("ROOT", ROOT)
    open(f"{work}/crate/Cargo.toml", "w", encoding="utf-8").write(manifest)


def nemalite(tables, work, writer):
    rust(tables, work)
    crate = {"cwd": f"{work}/crate"}
    names = [f"{table.name}{more}" for table, _, _ in tables for more in ("", "+auto")]
    # Their weights end up in `.seams/`, where the macro looks for them in the next build.
    learned = run("cargo", "run", "--release", "--features", "learn", "--", work, *names, **crate)
    weights = {name: int(size) for name, size in map(str.split, learned.splitlines())}
    for machine in MACHINES:
        flags = {"RUSTFLAGS": "-C target-cpu=x86-64-v3" if machine == "avx2" else ""}
        environment = os.environ | flags | {"CARGO_TARGET_DIR": f"{work}/crate/target/{machine}"}
        run("cargo", "build", "--release", **crate, env=environment)
        program = f"{work}/crate/target/{machine}/release/frozen"
        symbols = run("nm", "-S", program)
        for k, name in enumerate(names):
            took, same = run(program, work, name).split()
            if float(same) < 1:
                raise RuntimeError(f"{name}: only {same} of the answers are the same")
            is_auto = name.endswith("+auto")
            found = re.search(rf"^\S+ (\S+) \w ask_{'auto_' if is_auto else ''}{k // 2}$", symbols, re.M)
            method = "Nemalite, auto" if is_auto else "Nemalite"
            writer.writerow([name.removesuffix("+auto"), method, machine, took, int(found[1], 16) + weights[name]])


def main(folder, out, work="/tmp/nemalite-native"):
    os.makedirs(work, exist_ok=True)
    names = sorted(name[:-4] for name in os.listdir(folder) if name.endswith(".npz"))
    tables = []
    for name in names:
        table = Table(folder, name)
        learn, asks = split(len(table.y), 0)
        rows = np.resize(asks, 5_000)
        path = f"{work}/{name}.f32"
        table.x[rows].astype(np.float32).tofile(path)
        SHAPES[path] = (len(rows), table.x.shape[1])
        write(f"{work}/{name}.csv", table.x[learn], table.y[learn], table.is_flag, table.x[learn])
        tables.append((table, learn, path))
    with open(out, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["table", "method", "machine", "nanoseconds", "bytes"])
        nemalite(tables, work, writer)
        file.flush()
        print("Nemalite is done", flush=True)
        for table, learn, path in tables:
            x = table.x[learn].astype(np.float32)
            asked = np.fromfile(path, np.float32).reshape(shape_of(path))
            for name in DEFAULT:
                fitted = Fitted(DEFAULT[name], x, table.y[learn], table.classes)
                classes = len(fitted.found)
                expected = fitted.model.predict_proba(asked).argmax(axis=1)
                competitor(name, fitted, classes, path, expected, work, writer, table.name)
            file.flush()
            print(table.name, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
