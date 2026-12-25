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

# `needs_a_look` comes last, because it learns from the mistakes of the others.
for function in names_the_shop part_of_address looks_like_total needs_a_look; do
    cargo run --quiet --release --features tune --bin sroie -- labels "$data" "$function" |
        cargo kintsugi label "$function" -
    cargo kintsugi freeze "$function"
done
cargo run --quiet --release --bin sroie -- measure "$data"
