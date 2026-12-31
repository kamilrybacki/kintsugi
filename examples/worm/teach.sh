#!/bin/sh
# Lets worms crawl, labels, trains and measures everything again. Needs no downloads and a few seconds.
set -eu
cd "$(dirname "$0")"

rm -rf .nemalite nemalite.lock
for life in fed starved; do
    cargo run --quiet --release --features tune --bin life -- labels $life | cargo nemalite label turn_when_$life -
    cargo nemalite freeze turn_when_$life
done
cargo run --quiet --release --bin life -- measure
