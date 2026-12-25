#!/bin/sh
# Simulates, labels, trains and measures everything again. Needs no downloads and about a minute.
set -eu
cd "$(dirname "$0")"

rm -rf .seams kintsugi.lock
cargo run --quiet --release --features tune --bin simulate -- labels | cargo kintsugi label in_crystal -
cargo kintsugi freeze in_crystal
cargo run --quiet --release --bin simulate -- measure
