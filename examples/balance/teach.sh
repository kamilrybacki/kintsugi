#!/bin/sh
# Simulates, labels, trains and measures everything again. Needs no downloads and about a minute.
set -eu
cd "$(dirname "$0")"

rm -rf .seams kintsugi.lock
cargo run --quiet --release --features tune --bin race -- labels | cargo kintsugi label push_right -
cargo kintsugi freeze push_right
cargo run --quiet --release --bin race -- measure
