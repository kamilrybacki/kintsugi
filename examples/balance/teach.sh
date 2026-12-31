#!/bin/sh
# Simulates, labels, trains and measures everything again. Needs no downloads and about a minute.
set -eu
cd "$(dirname "$0")"

rm -rf .nemalite nemalite.lock
cargo run --quiet --release --features tune --bin race -- labels | cargo nemalite label push_right -
cargo nemalite freeze push_right
cargo run --quiet --release --bin race -- measure
