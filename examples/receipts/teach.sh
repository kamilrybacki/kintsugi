#!/bin/sh
# Labels, trains and measures everything again, from the public answers to the frozen weights.
set -eu
cd "$(dirname "$0")"

data=${1:-target-data}
if [ ! -d "$data" ]; then
    git clone --quiet --depth 1 --filter=blob:none --sparse https://github.com/zzzDavid/ICDAR-2019-SROIE "$data.git"
    git -C "$data.git" sparse-checkout set --no-cone '/data/box/*' '/data/key/*'
    mv "$data.git/data" "$data"
    rm -rf "$data.git"
fi

sroie() { cargo run --quiet --release --features tune --bin sroie -- "$@"; }

# Trains the first three functions, without one group of shops if there is an argument.
teach_readers() {
    rm -rf .nemalite nemalite.lock
    for function in names_the_shop part_of_address looks_like_total; do
        sroie labels "$data" "$function" "$@" | cargo nemalite label "$function" - 2>/dev/null
        cargo nemalite freeze "$function"
    done
}

# `needs_a_look` learns from mistakes on receipts that the others haven't seen.
readings=$(mktemp -d)
for group in 0 1 2 3 4; do
    echo "== without group $group"
    teach_readers "$group"
    sroie labels "$data" needs_a_look "$group" > "$readings/$group.csv"
done

echo "== with all groups"
teach_readers
for group in 0 1 2 3 4; do
    cargo nemalite label needs_a_look "$readings/$group.csv" 2>/dev/null
done
rm -r "$readings"
cargo nemalite freeze needs_a_look

sroie measure "$data"
